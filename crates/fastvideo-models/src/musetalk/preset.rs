//! MuseTalk v1.5 preset: architecture dims and inference defaults.
//!
//! Every number here is from the pinned upstream sources (see
//! `docs/ports/musetalk.md`): `TMElyralab/MuseTalk` at
//! `c7513c27150a86d8c11222a5058940269fd06196` (`musetalkV15/musetalk.json`,
//! `scripts/inference.py` defaults, `musetalk/utils/audio_processor.py`),
//! `stabilityai/sd-vae-ft-mse` config, and `openai/whisper-tiny` config.
//! No CUDA and no weight loading: the device port
//! (`fastvideo_cudarc::musetalk`) consumes these structs.

/// Registry preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuseTalkPreset {
    V15,
}

impl MuseTalkPreset {
    pub fn as_str(self) -> &'static str {
        "musetalk_v15"
    }

    /// Upstream training / recommended input rate (`--fps 25`).
    pub fn default_fps(self) -> f64 {
        25.0
    }

    /// Face crop edge the UNet/VAE see (`crop resized 256x256`).
    pub fn crop_size(self) -> usize {
        256
    }

    /// v1.5 `--extra_margin 10`: pixels upstream adds below the chin
    /// (`y2`, clamped to frame height) when deriving a box. Bbox input
    /// to this port is the FINAL crop box with that margin already
    /// included (oracle fixtures include it); the port never adds it.
    pub fn extra_margin(self) -> i32 {
        10
    }

    /// `--audio_padding_length_left/right 2` (video frames of context).
    pub fn audio_padding_frames(self) -> usize {
        2
    }

    /// `--left_cheek_width 90 --right_cheek_width 90` (at 512 parse scale).
    pub fn cheek_width(self) -> usize {
        90
    }

    /// `--batch_size 8` upstream; the sidecar may batch differently, but
    /// parity fixtures are dumped at this size and at 1.
    pub fn default_batch_size(self) -> usize {
        8
    }

    pub fn config(self) -> MuseTalkConfig {
        MuseTalkConfig::for_preset(self)
    }
}

/// Everything one MuseTalk variant needs.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseTalkConfig {
    pub unet: UnetConfig,
    pub vae: VaeConfig,
    pub whisper: WhisperConfig,
    pub bisenet: BiSeNetConfig,
}

impl MuseTalkConfig {
    pub fn for_preset(preset: MuseTalkPreset) -> Self {
        match preset {
            MuseTalkPreset::V15 => Self {
                unet: UnetConfig::v15(),
                vae: VaeConfig::sd_vae_ft_mse(),
                whisper: WhisperConfig::tiny_encoder(),
                bisenet: BiSeNetConfig::face_parse(),
            },
        }
    }

    /// Toy dims for host/reference tests (shapes only; not a checkpoint).
    pub fn tiny() -> Self {
        Self {
            unet: UnetConfig::tiny(),
            vae: VaeConfig::tiny(),
            whisper: WhisperConfig::tiny(),
            bisenet: BiSeNetConfig::tiny(),
        }
    }
}

/// Diffusers `UNet2DConditionModel` as `musetalkV15/musetalk.json` pins it
/// (SD1.4-derived; `sample_size=64` in the JSON is vestigial — the actual
/// latent grid for a 256 crop is 32x32).
#[derive(Debug, Clone, PartialEq)]
pub struct UnetConfig {
    /// Masked latent (4) ++ reference latent (4).
    pub in_channels: usize,
    pub out_channels: usize,
    /// Whisper-tiny hidden width; audio enters only via cross-attention.
    pub cross_attention_dim: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    /// Diffusers default: `num_attention_heads` falls back to
    /// `attention_head_dim`, i.e. 8 heads at every level.
    pub num_attention_heads: usize,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub downsample_padding: usize,
    /// `flip_sin_to_cos=true`, `freq_shift=0` (timestep embedding).
    pub flip_sin_to_cos: bool,
    pub freq_shift: f32,
    /// Down blocks that carry a transformer (cross-attention), by index:
    /// `CrossAttnDownBlock2D` x3 then plain `DownBlock2D`.
    pub down_cross_attention: Vec<bool>,
    /// Up blocks that carry a transformer: plain `UpBlock2D` then
    /// `CrossAttnUpBlock2D` x3.
    pub up_cross_attention: Vec<bool>,
}

impl UnetConfig {
    pub fn v15() -> Self {
        Self {
            in_channels: 8,
            out_channels: 4,
            cross_attention_dim: 384,
            block_out_channels: vec![320, 640, 1280, 1280],
            layers_per_block: 2,
            num_attention_heads: 8,
            norm_num_groups: 32,
            norm_eps: 1e-5,
            downsample_padding: 1,
            flip_sin_to_cos: true,
            freq_shift: 0.0,
            down_cross_attention: vec![true, true, true, false],
            up_cross_attention: vec![false, true, true, true],
        }
    }

    pub fn tiny() -> Self {
        Self {
            in_channels: 8,
            out_channels: 4,
            cross_attention_dim: 16,
            block_out_channels: vec![32, 64],
            layers_per_block: 1,
            num_attention_heads: 2,
            norm_num_groups: 8,
            norm_eps: 1e-5,
            downsample_padding: 1,
            flip_sin_to_cos: true,
            freq_shift: 0.0,
            down_cross_attention: vec![true, false],
            up_cross_attention: vec![false, true],
        }
    }

    /// Time-embedding width: `block_out_channels[0] * 4` (1280 for v1.5).
    pub fn time_embedding_dim(&self) -> usize {
        self.block_out_channels[0] * 4
    }

    /// BasicTransformerBlocks: one per resnet layer of a cross-attention
    /// block, plus the mid block's one. 16 for v1.5 (6 down + 1 mid + 9 up;
    /// up blocks hold `layers_per_block + 1` resnets).
    pub fn transformer_blocks(&self) -> usize {
        let down: usize =
            self.down_cross_attention.iter().filter(|&&c| c).count() * self.layers_per_block;
        let up: usize =
            self.up_cross_attention.iter().filter(|&&c| c).count() * (self.layers_per_block + 1);
        down + 1 + up
    }
}

/// Diffusers `AutoencoderKL` (`stabilityai/sd-vae-ft-mse`): encoder and
/// decoder both run (masked + reference crops in, generated crop out).
#[derive(Debug, Clone, PartialEq)]
pub struct VaeConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    /// Diffusers default; the checkpoint config does not carry it.
    pub scaling_factor: f32,
    pub sample_size: usize,
}

impl VaeConfig {
    pub fn sd_vae_ft_mse() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 4,
            block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2,
            norm_num_groups: 32,
            norm_eps: 1e-6,
            scaling_factor: 0.18215,
            sample_size: 256,
        }
    }

    pub fn tiny() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 4,
            block_out_channels: vec![16, 32],
            layers_per_block: 1,
            norm_num_groups: 8,
            norm_eps: 1e-6,
            scaling_factor: 0.18215,
            sample_size: 32,
        }
    }

    /// Latent edge for a square crop: three stride-2 downsamples
    /// (256 -> 32 for v1.5).
    pub fn latent_size(&self, crop: usize) -> usize {
        crop >> (self.block_out_channels.len() - 1)
    }
}

/// Whisper-tiny **encoder only** (`openai/whisper-tiny`): the decoder and
/// token embedding are stripped at fetch time. All 5 hidden layers
/// (embedding output + 4 encoder layers) feed the UNet context.
#[derive(Debug, Clone, PartialEq)]
pub struct WhisperConfig {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    /// Log-mel bins (`feature_size` of the preprocessor config).
    pub num_mel_bins: usize,
    pub max_source_positions: usize,
    /// Audio sample rate the mel front-end expects.
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    /// Seconds per mel segment (30 s, non-overlapping).
    pub chunk_length_s: usize,
}

impl WhisperConfig {
    pub fn tiny_encoder() -> Self {
        Self {
            d_model: 384,
            encoder_layers: 4,
            encoder_attention_heads: 6,
            encoder_ffn_dim: 1536,
            num_mel_bins: 80,
            max_source_positions: 1500,
            sample_rate: 16_000,
            n_fft: 400,
            hop_length: 160,
            chunk_length_s: 30,
        }
    }

    pub fn tiny() -> Self {
        Self {
            d_model: 16,
            encoder_layers: 2,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 32,
            num_mel_bins: 80,
            max_source_positions: 1500,
            sample_rate: 16_000,
            n_fft: 400,
            hop_length: 160,
            chunk_length_s: 30,
        }
    }

    /// Hidden states kept per position: embedding output + every layer.
    pub fn hidden_layers(&self) -> usize {
        self.encoder_layers + 1
    }

    /// Encoder positions per second: mel at `sample_rate / hop_length`
    /// (100 Hz), halved by the stride-2 conv stem (50 Hz).
    pub fn positions_per_second(&self) -> f64 {
        f64::from(self.sample_rate) / self.hop_length as f64 / 2.0
    }

    /// Mel frames per segment (`nb_max_frames`, 3000 for 30 s).
    pub fn mel_frames_per_chunk(&self) -> usize {
        self.chunk_length_s * self.sample_rate as usize / self.hop_length
    }
}

/// BiSeNet face parsing (`79999_iter.pth`, CelebAMask-HQ 19 classes) for
/// the jaw blend mask. Parsed at 512x512.
#[derive(Debug, Clone, PartialEq)]
pub struct BiSeNetConfig {
    pub num_classes: usize,
    pub parse_size: usize,
    /// Class indices the jaw mask is built from (see docs/ports/musetalk.md).
    pub skin_class: usize,
    pub nose_class: usize,
    pub mouth_classes: [usize; 3],
}

impl BiSeNetConfig {
    pub fn face_parse() -> Self {
        Self {
            num_classes: 19,
            parse_size: 512,
            skin_class: 1,
            nose_class: 10,
            mouth_classes: [11, 12, 13],
        }
    }

    pub fn tiny() -> Self {
        Self {
            num_classes: 19,
            parse_size: 64,
            skin_class: 1,
            nose_class: 10,
            mouth_classes: [11, 12, 13],
        }
    }
}

/// Output frames for `duration_s` of speech at `fps`:
/// `floor(duration_s * fps)` (`get_whisper_chunk`). Source frames
/// ping-pong cycle when the clip is shorter (upstream behaviour).
pub fn num_output_frames(duration_s: f64, fps: f64) -> usize {
    (duration_s * fps).floor().max(0.0) as usize
}

/// Whisper positions kept for `duration_s`: `floor(duration_s * 50)`,
/// trimming the 30 s segment padding.
pub fn whisper_positions(duration_s: f64, cfg: &WhisperConfig) -> usize {
    (duration_s * cfg.positions_per_second()).floor().max(0.0) as usize
}

/// The audio context window of video frame `frame`, as a half-open range
/// of whisper positions (before zero-padding): `2 * (left + right + 1)`
/// positions (10 at the defaults, a +-2-video-frame window at 25 fps),
/// starting at `floor(frame * 50 / fps) - ceil(50 / fps) * left`.
/// Positions outside `0..total` are the zero-padded edge tokens (they
/// still receive positional encoding upstream).
pub fn audio_window(
    frame: usize,
    fps: f64,
    padding_frames: usize,
    cfg: &WhisperConfig,
) -> (i64, usize) {
    let per_frame = cfg.positions_per_second() / fps;
    let start = (frame as f64 * per_frame).floor() as i64
        - (per_frame.ceil() as i64) * padding_frames as i64;
    (start, 2 * (2 * padding_frames + 1))
}

/// Context tokens per frame after the time-major rearrange
/// `[window, hidden_layers, d] -> [window * hidden_layers, d]` (50 x 384
/// at the defaults: 10 positions x 5 hidden layers).
pub fn context_tokens(padding_frames: usize, cfg: &WhisperConfig) -> usize {
    2 * (2 * padding_frames + 1) * cfg.hidden_layers()
}

/// Parse the v1 bbox override (`FASTVIDEO_MUSETALK_BBOX`, also the
/// gpucheck `--bbox` flag): either one inline box `x1,y1,x2,y2` (repeated
/// for every frame by the caller) or a path to a file holding one box per
/// line (`x1,y1,x2,y2`, whitespace or commas) or a JSON array of
/// `[x1, y1, x2, y2]` arrays. Boxes are FINAL upstream crop boxes:
/// landmark extent with v1.5 `extra_margin +10` already included in
/// `y2` (as oracle fixtures record them); a single box is a static
/// face. There is no detector in v1 — see docs/ports/musetalk.md.
pub fn parse_bboxes(spec: &str) -> Result<Vec<[i32; 4]>, String> {
    let spec = spec.trim();
    if spec.is_empty() {
        return Err("empty bbox spec".into());
    }
    if let Ok(b) = parse_box(spec) {
        return Ok(vec![b]);
    }
    let text = std::fs::read_to_string(spec).map_err(|e| {
        format!("bbox {spec}: not an inline x1,y1,x2,y2 box and not a readable file: {e}")
    })?;
    parse_bboxes_text(&text)
}

/// [`parse_bboxes`] for already-read file contents.
pub fn parse_bboxes_text(text: &str) -> Result<Vec<[i32; 4]>, String> {
    let text = text.trim();
    if text.starts_with('[') {
        let v: Vec<[i32; 4]> = serde_json::from_str(text)
            .map_err(|e| format!("bbox JSON: want [[x1,y1,x2,y2],...]: {e}"))?;
        if v.is_empty() {
            return Err("bbox JSON: no boxes".into());
        }
        return v.into_iter().map(validate_box).collect();
    }
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        out.push(parse_box(line).map_err(|e| format!("bbox line {}: {e}", i + 1))?);
    }
    if out.is_empty() {
        return Err("bbox file: no boxes".into());
    }
    Ok(out)
}

fn parse_box(s: &str) -> Result<[i32; 4], String> {
    let parts: Vec<&str> = s
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|p| !p.is_empty())
        .collect();
    if parts.len() != 4 {
        return Err(format!("want x1,y1,x2,y2, got {s:?}"));
    }
    let mut b = [0i32; 4];
    for (i, p) in parts.iter().enumerate() {
        // Upstream coords are floats truncated to int; accept both.
        b[i] = p
            .parse::<i32>()
            .or_else(|_| p.parse::<f64>().map(|v| v as i32))
            .map_err(|_| format!("bbox coordinate {p:?} is not a number"))?;
    }
    validate_box(b)
}

fn validate_box(b: [i32; 4]) -> Result<[i32; 4], String> {
    if b[2] <= b[0] || b[3] <= b[1] {
        return Err(format!(
            "bbox {b:?}: want x2 > x1 and y2 > y1 (final crop box, extra_margin included)"
        ));
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v15_dims() {
        let c = MuseTalkConfig::for_preset(MuseTalkPreset::V15);
        assert_eq!(c.unet.in_channels, 8);
        assert_eq!(c.unet.cross_attention_dim, 384);
        assert_eq!(c.unet.time_embedding_dim(), 1280);
        assert_eq!(c.unet.transformer_blocks(), 16);
        assert_eq!(c.vae.latent_size(256), 32);
        assert_eq!(c.whisper.hidden_layers(), 5);
        assert_eq!(c.whisper.positions_per_second(), 50.0);
        assert_eq!(c.whisper.mel_frames_per_chunk(), 3000);
        assert_eq!(context_tokens(2, &c.whisper), 50);
    }

    #[test]
    fn audio_windows_at_25fps() {
        let w = WhisperConfig::tiny_encoder();
        // Frame i covers whisper [2i-4, 2i+6): a 10-position window.
        assert_eq!(audio_window(0, 25.0, 2, &w), (-4, 10));
        assert_eq!(audio_window(1, 25.0, 2, &w), (-2, 10));
        assert_eq!(audio_window(10, 25.0, 2, &w), (16, 10));
        assert_eq!(num_output_frames(10.0, 25.0), 250);
        assert_eq!(whisper_positions(10.0, &w), 500);
    }

    #[test]
    fn bbox_specs() {
        assert_eq!(
            parse_bboxes("221,276,464,524").unwrap(),
            vec![[221, 276, 464, 524]]
        );
        assert_eq!(
            parse_bboxes_text("221,276,464,524\n221 276 464 524\n")
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            parse_bboxes_text("[[221,276,464,524]]").unwrap(),
            vec![[221, 276, 464, 524]]
        );
        assert!(parse_bboxes("464,276,221,524").is_err());
        assert!(parse_bboxes_text("").is_err());
    }
}
