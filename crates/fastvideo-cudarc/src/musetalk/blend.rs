//! Host face geometry + blending, following upstream
//! `musetalk/utils/blending.py:get_image` and
//! `face_parsing/__init__.py:FaceParsing(mode="jaw")` exactly in structure:
//!
//! 1. generated 256x256 resized to the bbox (cv2 INTER_LINEAR);
//! 2. expanded square crop around the bbox (`expand=1.5`), black outside;
//! 3. BiSeNet parse of that crop at 512x512 -> jaw mask (skin dilated by
//!    the 33x33 cone+tail kernel, cheeks eroded by a 35x3 ellipse x2
//!    outside the central +-90px band, nose excluded, mouth/lips forced);
//! 4. mask resized back (PIL default = nearest for mode L), cropped to
//!    the bbox, pasted into a zero mask, top half of the expanded crop
//!    zeroed (`upper_boundary_ratio=0.5`), Gaussian feather
//!    `k = int(0.05 * crop_w // 2 * 2) + 1`, sigma 0 (cv2 derives it);
//! 5. composite. Outside the bbox the pasted face is the original frame,
//!    so compositing inside the bbox with the blurred mask is equivalent.
//!
//! Deviations: the 256 crop resize uses the repo's Lanczos-3
//! (`rt::esrgan::resize_lanczos3`) where upstream uses cv2 INTER_LANCZOS4;
//! PIL bilinear for the 512 parse input is reproduced with the standard
//! center-aligned mapping. Both are fixture items, flagged in the port doc.

use crate::rt::esrgan::resize_lanczos3;
use crate::wan::pipeline::{PipelineError, Result};

fn msg(s: impl Into<String>) -> PipelineError {
    PipelineError::Message(s.into())
}

/// Face bbox `[x1, y1, x2, y2]` in frame pixels, upstream convention
/// (landmark extent with v1.5 `extra_margin=10` already applied to y2 by
/// whoever produced the box; this port does not add it again).
pub type Bbox = [i32; 4];

pub const CROP: usize = 256;
pub const PARSE: usize = 512;
pub const CHEEK_WIDTH: i32 = 90;

/// Validate and clamp a bbox to the frame. Degenerate boxes are a loud
/// error (upstream's placeholder/skip policy misaligns frames; this port
/// refuses instead — see mod docs).
pub fn clamp_bbox(bbox: Bbox, width: usize, height: usize) -> Result<Bbox> {
    let [x1, y1, x2, y2] = bbox;
    let clamped = [
        x1.clamp(0, width as i32),
        y1.clamp(0, height as i32),
        x2.clamp(0, width as i32),
        y2.clamp(0, height as i32),
    ];
    if clamped[2] - clamped[0] < 8 || clamped[3] - clamped[1] < 8 {
        return Err(msg(format!(
            "MuseTalk: degenerate face bbox {bbox:?} in {width}x{height} frame"
        )));
    }
    Ok(clamped)
}

/// Extract the bbox region of an rgb24 frame as its own rgb24 image.
pub fn crop_rgb(frame: &[u8], width: usize, bbox: Bbox) -> Vec<u8> {
    let [x1, y1, x2, y2] = bbox;
    let (bw, bh) = ((x2 - x1) as usize, (y2 - y1) as usize);
    let mut out = vec![0u8; bw * bh * 3];
    for y in 0..bh {
        let src = ((y1 as usize + y) * width + x1 as usize) * 3;
        out[y * bw * 3..(y + 1) * bw * 3].copy_from_slice(&frame[src..src + bw * 3]);
    }
    out
}

/// Face crop resized anisotropically to 256x256 (upstream cv2
/// INTER_LANCZOS4; repo Lanczos-3 here, documented deviation).
pub fn face_crop_256(frame: &[u8], width: usize, bbox: Bbox) -> Vec<u8> {
    let [x1, y1, x2, y2] = bbox;
    let crop = crop_rgb(frame, width, bbox);
    resize_lanczos3(&crop, (x2 - x1) as usize, (y2 - y1) as usize, CROP, CROP)
}

/// Center-aligned bilinear resize of an rgb24 image (cv2 INTER_LINEAR /
/// PIL BILINEAR mapping: `src = (dst + 0.5) * scale - 0.5`, clamped).
pub fn resize_bilinear_rgb(src: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    if (w, h) == (ow, oh) {
        return src.to_vec();
    }
    let mut out = vec![0u8; ow * oh * 3];
    for oy in 0..oh {
        let sy = ((oy as f32 + 0.5) * h as f32 / oh as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(h - 1);
        let fy = sy - y0 as f32;
        for ox in 0..ow {
            let sx = ((ox as f32 + 0.5) * w as f32 / ow as f32 - 0.5).clamp(0.0, (w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let fx = sx - x0 as f32;
            for c in 0..3 {
                let p = |x: usize, y: usize| f32::from(src[(y * w + x) * 3 + c]);
                let v = p(x0, y0) * (1.0 - fx) * (1.0 - fy)
                    + p(x1, y0) * fx * (1.0 - fy)
                    + p(x0, y1) * (1.0 - fx) * fy
                    + p(x1, y1) * fx * fy;
                out[(oy * ow + ox) * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Upstream `get_crop_box(box, expand=1.5)`: square of half-side
/// `s = int(max(w, h) // 2 * 1.5)` around the bbox center. Returns the
/// crop box `[x_s, y_s, x_e, y_e]` (may extend outside the frame).
pub fn expanded_crop_box(bbox: Bbox) -> Bbox {
    let [x, y, x1, y1] = bbox;
    let (xc, yc) = ((x + x1) / 2, (y + y1) / 2);
    let s = ((x1 - x).max(y1 - y) / 2) as f64 * 1.5;
    let s = s as i32;
    [xc - s, yc - s, xc + s, yc + s]
}

/// Expanded crop as rgb24, black-padded outside the frame (PIL crop).
pub fn expanded_crop(frame: &[u8], width: usize, height: usize, crop_box: Bbox) -> Vec<u8> {
    let [xs, ys, xe, ye] = crop_box;
    let (cw, ch) = ((xe - xs) as usize, (ye - ys) as usize);
    let mut out = vec![0u8; cw * ch * 3];
    for oy in 0..ch {
        let fy = ys + oy as i32;
        if fy < 0 || fy >= height as i32 {
            continue;
        }
        for ox in 0..cw {
            let fx = xs + ox as i32;
            if fx < 0 || fx >= width as i32 {
                continue;
            }
            let s = (fy as usize * width + fx as usize) * 3;
            let d = (oy * cw + ox) * 3;
            out[d..d + 3].copy_from_slice(&frame[s..s + 3]);
        }
    }
    out
}

/// BiSeNet input tensor values `[3, 512, 512]`: expanded crop resized
/// bilinear to 512, ImageNet normalize (upstream `FaceParsing` preprocess).
pub fn parse_input(expanded: &[u8], cw: usize, ch: usize) -> Vec<f32> {
    let img = resize_bilinear_rgb(expanded, cw, ch, PARSE, PARSE);
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    let mut out = vec![0.0f32; 3 * PARSE * PARSE];
    for c in 0..3 {
        for i in 0..PARSE * PARSE {
            out[c * PARSE * PARSE + i] = (f32::from(img[i * 3 + c]) / 255.0 - mean[c]) / std[c];
        }
    }
    out
}

/// Argmax class map at 512x512 from BiSeNet host logits `[19, 64, 64]`,
/// bilinear-upsampled with align_corners=True on the fly (upstream
/// `F.interpolate(..., mode='bilinear', align_corners=True)` then argmax).
pub fn parse_argmax_512(logits: &[f32]) -> Vec<u8> {
    const G: usize = 64;
    let mut out = vec![0u8; PARSE * PARSE];
    for oy in 0..PARSE {
        let sy = oy as f32 * (G - 1) as f32 / (PARSE - 1) as f32;
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(G - 1);
        let fy = sy - y0 as f32;
        for ox in 0..PARSE {
            let sx = ox as f32 * (G - 1) as f32 / (PARSE - 1) as f32;
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(G - 1);
            let fx = sx - x0 as f32;
            let (mut best, mut best_v) = (0u8, f32::NEG_INFINITY);
            for c in 0..19 {
                let base = c * G * G;
                let v = logits[base + y0 * G + x0] * (1.0 - fx) * (1.0 - fy)
                    + logits[base + y0 * G + x1] * fx * (1.0 - fy)
                    + logits[base + y1 * G + x0] * (1.0 - fx) * fy
                    + logits[base + y1 * G + x1] * fx * fy;
                if v > best_v {
                    best_v = v;
                    best = c as u8;
                }
            }
            out[oy * PARSE + ox] = best;
        }
    }
    out
}

/// Upstream cone+tail dilation kernel (33x33): rows 10..21 widen by 2,
/// rows 21..33 keep the base width. Transcribed from
/// `face_parsing/__init__.py` (cone_height 21, tail_height 12).
pub fn cone_kernel() -> Vec<Vec<bool>> {
    let (cone, tail) = (21usize, 12usize);
    let total = cone + tail;
    let center = total / 2;
    let mut kernel = vec![vec![false; total]; total];
    for row in 0..cone {
        if row < cone / 2 {
            continue;
        }
        let width = 2 * (row - cone / 2) + 1;
        let start = center - width / 2;
        for cell in &mut kernel[row][start..start + width] {
            *cell = true;
        }
    }
    let base_width = kernel[cone - 1].iter().filter(|&&c| c).count();
    for row in cone..total {
        let start = center - base_width / 2;
        for cell in &mut kernel[row][start..start + base_width] {
            *cell = true;
        }
    }
    kernel
}

/// cv2 `getStructuringElement(MORPH_ELLIPSE, (35, 3))`: OpenCV's formula
/// gives a 35-wide middle row and a single center cell in the outer rows
/// (anchor (17, 1), dx = round(17 * sqrt(1 - dy^2)) = 0 for |dy| = 1).
pub fn cheek_kernel() -> Vec<Vec<bool>> {
    let (w, h) = (35usize, 3usize);
    let (ax, ay) = ((w / 2) as i32, (h / 2) as i32);
    let mut kernel = vec![vec![false; w]; h];
    for (i, row) in kernel.iter_mut().enumerate() {
        let dy = i as i32 - ay;
        if dy.abs() <= ay {
            let dx = (f64::from(ax) * ((f64::from(ay * ay - dy * dy)) / f64::from(ay * ay)).sqrt())
                .round() as i32;
            let j1 = (ax - dx).max(0) as usize;
            let j2 = (ax + dx).min(w as i32 - 1) as usize;
            for cell in &mut row[j1..=j2] {
                *cell = true;
            }
        }
    }
    kernel
}

/// Binary dilate/erode with a kernel whose rows are contiguous segments
/// (both jaw kernels are), via per-row prefix sums: O(w*h*kernel_rows)
/// instead of O(w*h*kernel_area). cv2 morphology border: dilate sees 0
/// outside, erode sees 255 (morphologyDefaultBorderValue), so edges are
/// not eaten. Mask values are 0/255.
fn morph(mask: &[u8], w: usize, h: usize, kernel: &[Vec<bool>], dilate: bool) -> Vec<u8> {
    let kh = kernel.len();
    let kw = kernel[0].len();
    let (ay, ax) = ((kh / 2) as isize, (kw / 2) as isize);
    // Kernel row segments [lo, hi] inclusive, relative to the anchor.
    let segments: Vec<Vec<(isize, isize)>> = kernel
        .iter()
        .map(|row| {
            let mut segs = Vec::new();
            let mut start: Option<usize> = None;
            for (i, &on) in row.iter().enumerate() {
                match (on, start) {
                    (true, None) => start = Some(i),
                    (false, Some(s)) => {
                        segs.push((s as isize - ax, i as isize - 1 - ax));
                        start = None;
                    }
                    _ => {}
                }
            }
            if let Some(s) = start {
                segs.push((s as isize - ax, kw as isize - 1 - ax));
            }
            segs
        })
        .collect();
    // Prefix counts of 255 cells per row.
    let mut prefix = vec![0i32; h * (w + 1)];
    for y in 0..h {
        for x in 0..w {
            prefix[y * (w + 1) + x + 1] =
                prefix[y * (w + 1) + x] + i32::from(mask[y * w + x] == 255);
        }
    }
    let count255 = |y: usize, lo: isize, hi: isize| -> i32 {
        let lo = lo.clamp(0, w as isize) as usize;
        let hi = (hi + 1).clamp(0, w as isize) as usize;
        if hi <= lo {
            0
        } else {
            prefix[y * (w + 1) + hi] - prefix[y * (w + 1) + lo]
        }
    };
    let mut out = vec![0u8; w * h];
    for y in 0..h as isize {
        for x in 0..w as isize {
            let mut hit = !dilate; // dilate: any 255; erode: all 255
            'rows: for (ky, segs) in segments.iter().enumerate() {
                let sy = y + ky as isize - ay;
                if sy < 0 || sy >= h as isize {
                    continue; // outside: 0 for dilate, 255 for erode
                }
                for &(lo, hi) in segs {
                    let (lo, hi) = (x + lo, x + hi);
                    let inside = (hi.min(w as isize - 1) - lo.max(0) + 1).max(0) as i32;
                    let ones = count255(sy as usize, lo, hi);
                    if dilate && ones > 0 {
                        hit = true;
                        break 'rows;
                    }
                    if !dilate && ones < inside {
                        hit = false;
                        break 'rows;
                    }
                }
            }
            out[y as usize * w + x as usize] = if hit { 255 } else { 0 };
        }
    }
    out
}

/// Jaw mask at 512x512 (255/0) from the argmax parse, upstream
/// `mode="jaw"`: dilate skin (1), erode cheeks x2, keep eroded outside
/// the central band and dilated inside it, exclude nose (10), force
/// mouth/lips (11, 12, 13). Cheek band: cv2 rectangles
/// `(0,0)-(256-90,512)` and `(256+90,0)-(512,512)`, inclusive.
pub fn jaw_mask_512(parse: &[u8]) -> Vec<u8> {
    let skin: Vec<u8> = parse
        .iter()
        .map(|&c| if c == 1 { 255 } else { 0 })
        .collect();
    let dilated = morph(&skin, PARSE, PARSE, &cone_kernel(), true);
    let cheek = cheek_kernel();
    let eroded = morph(
        &morph(&dilated, PARSE, PARSE, &cheek, false),
        PARSE,
        PARSE,
        &cheek,
        false,
    );
    let center = (PARSE / 2) as i32;
    let mut out = vec![0u8; PARSE * PARSE];
    for y in 0..PARSE {
        for x in 0..PARSE {
            let i = y * PARSE + x;
            let in_cheek = (x as i32) <= center - CHEEK_WIDTH || (x as i32) >= center + CHEEK_WIDTH;
            let region = if in_cheek { eroded[i] } else { dilated[i] };
            let mut m = region == 255 && parse[i] != 10;
            if matches!(parse[i], 11 | 12 | 13) {
                m = true;
            }
            out[i] = if m { 255 } else { 0 };
        }
    }
    out
}

/// Gaussian blur kernel size upstream: `int(0.05 * crop_w // 2 * 2) + 1`.
pub fn blur_kernel_size(crop_w: usize) -> usize {
    ((0.05 * crop_w as f64) as usize / 2 * 2) + 1
}

/// Separable Gaussian blur, cv2 sigma-from-ksize
/// (`sigma = 0.3 * ((k-1) * 0.5 - 1) + 0.8`), BORDER_REFLECT_101.
pub fn gaussian_blur(mask: &[u8], w: usize, h: usize, k: usize) -> Vec<u8> {
    if k <= 1 {
        return mask.to_vec();
    }
    let sigma = 0.3 * ((k as f64 - 1.0) * 0.5 - 1.0) + 0.8;
    let r = (k / 2) as isize;
    let mut weights: Vec<f64> = (-r..=r)
        .map(|i| (-(i as f64).powi(2) / (2.0 * sigma * sigma)).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    for v in &mut weights {
        *v /= sum;
    }
    let reflect = |i: isize, n: usize| -> usize {
        // reflect101: fedcba|abcdefgh|hgfedcb
        let n = n as isize;
        let period = 2 * n - 2;
        let mut i = i % period;
        if i < 0 {
            i += period;
        }
        if i >= n {
            i = period - i;
        }
        i as usize
    };
    let mut tmp = vec![0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (ki, &wt) in weights.iter().enumerate() {
                let sx = reflect(x as isize + ki as isize - r, w);
                acc += wt * f64::from(mask[y * w + sx]);
            }
            tmp[y * w + x] = acc;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (ki, &wt) in weights.iter().enumerate() {
                let sy = reflect(y as isize + ki as isize - r, h);
                acc += wt * tmp[sy * w + x];
            }
            out[y * w + x] = acc.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Full blend mask in expanded-crop coordinates (blurred, 0..255):
/// jaw mask -> nearest resize to crop size -> crop to bbox -> paste into
/// zeros -> zero top half -> Gaussian feather. Returns
/// `(mask, crop_box, crop_w, crop_h)`.
pub fn blend_mask(
    frame: &[u8],
    width: usize,
    height: usize,
    bbox: Bbox,
    parse: &[u8],
) -> (Vec<u8>, Bbox, usize, usize) {
    let crop_box = expanded_crop_box(bbox);
    let (cw, ch) = (
        (crop_box[2] - crop_box[0]) as usize,
        (crop_box[3] - crop_box[1]) as usize,
    );
    let _ = (frame, width, height); // geometry only; parse came from this crop
    let jaw = jaw_mask_512(parse);
    // PIL resize (nearest for mode L) 512 -> (cw, ch).
    let mut mask = vec![0u8; cw * ch];
    for y in 0..ch {
        let sy = (y * PARSE / ch).min(PARSE - 1);
        for x in 0..cw {
            let sx = (x * PARSE / cw).min(PARSE - 1);
            mask[y * cw + x] = jaw[sy * PARSE + sx];
        }
    }
    // Keep only the bbox sub-rectangle, zero elsewhere, zero the top half
    // of the expanded crop.
    let (ox, oy) = (bbox[0] - crop_box[0], bbox[1] - crop_box[1]);
    let (bw, bh) = (bbox[2] - bbox[0], bbox[3] - bbox[1]);
    let top = ch / 2;
    let mut kept = vec![0u8; cw * ch];
    for y in 0..ch {
        if y < top {
            continue;
        }
        for x in 0..cw {
            let (lx, ly) = (x as i32 - ox, y as i32 - oy);
            if lx >= 0 && lx < bw && ly >= 0 && ly < bh {
                kept[y * cw + x] = mask[y * cw + x];
            }
        }
    }
    let blurred = gaussian_blur(&kept, cw, ch, blur_kernel_size(cw));
    (blurred, crop_box, cw, ch)
}

/// Composite the generated 256 face into a copy of the frame: resize to
/// the bbox (bilinear), alpha-blend with the expanded-crop mask sampled
/// at bbox positions.
pub fn composite(
    frame: &[u8],
    width: usize,
    bbox: Bbox,
    generated256: &[u8],
    mask: &[u8],
    crop_box: Bbox,
    crop_w: usize,
) -> Vec<u8> {
    let [x1, y1, x2, y2] = bbox;
    let (bw, bh) = ((x2 - x1) as usize, (y2 - y1) as usize);
    let face = resize_bilinear_rgb(generated256, CROP, CROP, bw, bh);
    let (ox, oy) = ((x1 - crop_box[0]) as usize, (y1 - crop_box[1]) as usize);
    let mut out = frame.to_vec();
    for y in 0..bh {
        for x in 0..bw {
            let a = f32::from(mask[(oy + y) * crop_w + (ox + x)]) / 255.0;
            if a <= 0.0 {
                continue;
            }
            let d = ((y1 as usize + y) * width + x1 as usize + x) * 3;
            let s = (y * bw + x) * 3;
            for c in 0..3 {
                let v = f32::from(face[s + c]) * a + f32::from(out[d + c]) * (1.0 - a);
                out[d + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}
