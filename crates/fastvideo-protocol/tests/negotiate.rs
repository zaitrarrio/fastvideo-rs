//! Table-driven `negotiate()` tests (design §7.2): grids, canvases, tasks,
//! knobs, audio, and every §4.7 gap that negotiation detects.

mod common;

use std::collections::BTreeMap;

use common::*;
use fastvideo_models::h3::config as h3cfg;
use fastvideo_protocol::*;

// ---- frame grids ------------------------------------------------------------------

#[test]
fn h3_grid_matches_fastvideo_models() {
    let g = FrameGrid::h3();
    assert_eq!(
        (g.step, g.offset, g.min, g.max, g.default),
        (17, 5, 107, 362, 124),
        "4..15 s at 24 fps (MiniMax admits 4 s), default 5 s"
    );
    for n in 1..400 {
        let aligned = h3cfg::align_num_frames(n as usize) as u32;
        assert_eq!(g.next_on_grid(n), Some(aligned), "n={n}");
        let expect = (107..=362).contains(&aligned).then_some(aligned);
        assert_eq!(g.align_up(n), expect, "n={n}");
        assert_eq!(
            g.contains(n),
            n == aligned && (107..=362).contains(&n),
            "n={n}"
        );
    }
}

#[test]
fn frame_grid_edges() {
    let g = FrameGrid::new(4, 1, 49, 121, 81);
    assert!(g.on_grid(1) && g.on_grid(49) && g.on_grid(121) && !g.on_grid(0) && !g.on_grid(50));
    assert_eq!(g.next_on_grid(0), Some(1));
    assert_eq!(g.next_on_grid(50), Some(53));
    assert_eq!(g.align_up(10), None, "below min after snapping");
    assert_eq!(g.align_up(122), None, "above max");
    assert_eq!(g.align_up(121), Some(121));
    let g = FrameGrid::new(8, 1, 9, u32::MAX - 6, 9);
    assert_eq!(
        g.next_on_grid(u32::MAX),
        None,
        "overflow is None, not a panic"
    );
    let fixed = FrameGrid::new(0, 33, 33, 33, 33);
    assert!(fixed.contains(33) && !fixed.contains(34));
    assert_eq!(fixed.align_up(10), Some(33));
    assert_eq!(fixed.align_up(34), None);
}

#[test]
fn seconds_to_frames_per_design_7_2() {
    // H3 5 s -> 124 (fal: 5.167 s), 10 s -> 243, 15 s -> 362.
    for (s, n) in [(5.0, 124), (10.0, 243), (15.0, 362), (5.1, 124), (5.2, 141)] {
        let mut r = t2v("fasth3", "a cat");
        seconds(&mut r, s);
        assert_eq!(nego(&r, &h3()).unwrap().num_frames, n, "{s} s");
    }
    // LTX 6 s @ 24 -> 145; 20 s -> 481.
    for (s, n) in [(6.0, 145), (8.0, 193), (10.0, 241), (20.0, 481)] {
        let mut r = t2v("ltx2_distilled_23", "a cat");
        seconds(&mut r, s);
        assert_eq!(nego(&r, &ltx23()).unwrap().num_frames, n, "{s} s");
    }
    // FastWan 49..=121 on 4k+1.
    for n in (49..=121).step_by(4) {
        let mut r = t2v("fastwan", "a cat");
        frames(&mut r, n, Snap::Exact);
        assert_eq!(nego(&r, &fastwan()).unwrap().num_frames, n);
    }
    for n in [45, 50, 120, 125] {
        let mut r = t2v("fastwan", "a cat");
        frames(&mut r, n, Snap::Exact);
        let e = err_of(nego(&r, &fastwan()));
        assert_eq!(
            (e.kind, e.param.as_deref()),
            (ErrorKind::InvalidRequest, Some("num_frames")),
            "{n}"
        );
    }
}

#[test]
fn exact_frames_error_names_nearest() {
    let mut r = t2v("fasth3", "x");
    frames(&mut r, 125, Snap::Exact);
    let e = err_of(nego(&r, &h3()));
    assert_eq!(e.kind, ErrorKind::InvalidRequest);
    assert!(e.message.contains("nearest valid: 141"), "{}", e.message);
    frames(&mut r, 125, Snap::AlignUp);
    assert_eq!(nego(&r, &h3()).unwrap().num_frames, 141);
}

#[test]
fn length_errors_and_defaults() {
    let mut r = t2v("fasth3", "x");
    assert_eq!(nego(&r, &h3()).unwrap().num_frames, 124, "model default");
    seconds(&mut r, 16.0);
    assert_eq!(err_of(nego(&r, &h3())).param.as_deref(), Some("duration"));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        seconds(&mut r, bad);
        assert_eq!(
            err_of(nego(&r, &h3())).kind,
            ErrorKind::InvalidRequest,
            "{bad}"
        );
    }
    r.timing.length = Length::Auto;
    assert_eq!(err_of(nego(&r, &h3())).kind, ErrorKind::InvalidRequest);
    let mut w = t2v("fastwan", "x");
    assert_eq!(nego(&w, &fastwan()).unwrap().num_frames, 81);
    w.timing.length = Length::Auto;
    assert_eq!(err_of(nego(&w, &fastwan())).kind, ErrorKind::InvalidRequest);
}

// ---- H3 4 s (E3) --------------------------------------------------------------------

#[test]
fn h3_four_seconds_negotiates_to_107_frames() {
    for exact in [false, true] {
        let mut r = t2v("fasth3", "x");
        if exact {
            frames(&mut r, 107, Snap::Exact);
        } else {
            seconds(&mut r, 4.0);
        }
        let j = negotiate(&r, &h3(), &StagedInputs::default()).expect("4 s is on the H3 grid");
        assert_eq!(j.num_frames, 107);
    }
}

// ---- §4.7 gap table ----------------------------------------------------------------

#[test]
fn gap_table() {
    struct Case {
        name: &'static str,
        caps: ModelCaps,
        req: GenerationRequest,
        gap: GapId,
    }
    let mut cases = Vec::new();

    let mut r = t2v("fasth3", "x");
    r.canvas = CanvasSpec::Aspect {
        ratio: Ratio::R16_9,
        short_edge: 1440,
    };
    cases.push(Case {
        name: "H3 2K",
        caps: h3(),
        req: r,
        gap: GapId::H3Resolution2K,
    });

    let mut r = t2v("fasth3", "x");
    r.canvas = CanvasSpec::Aspect {
        ratio: Ratio::R16_9,
        short_edge: 1080,
    };
    cases.push(Case {
        name: "H3 1080P",
        caps: h3(),
        req: r,
        gap: GapId::H3Refine1080P,
    });

    let mut r = t2v("fasth3", "x");
    r.audio_in = Some(AudioInput {
        media: url("https://e.x/a.wav"),
        role: AudioRole::TargetSoundtrack,
        max_s: None,
    });
    cases.push(Case {
        name: "H3 target audio",
        caps: h3(),
        req: r,
        gap: GapId::H3TargetAudio,
    });

    let mut r = t2v("fasth3", "x");
    r.task = Task::Ref2V;
    r.references = vec![Reference {
        kind: MediaKind::Image,
        media: url("https://e.x/r.png"),
    }];
    cases.push(Case {
        name: "H3 ref2va not loaded",
        caps: h3(),
        req: r,
        gap: GapId::H3Ref2vaNotLoaded,
    });

    let mut r = t2v("ltx", "x");
    r.task = Task::Keyframes;
    r.keyframes = vec![Keyframe {
        at: Anchor::Last,
        image: url("https://e.x/l.png"),
    }];
    cases.push(Case {
        name: "LTX last frame",
        caps: ltx23(),
        req: r,
        gap: GapId::LtxKeyframes,
    });

    let mut r = t2v("ltx", "x");
    r.task = Task::I2V;
    r.keyframes = vec![Keyframe {
        at: Anchor::First,
        image: url("https://e.x/f.png"),
    }];
    cases.push(Case {
        name: "LTX-2.5 I2V",
        caps: ltx25(),
        req: r,
        gap: GapId::Ltx25I2V,
    });

    let mut r = t2v("ltx", "x");
    r.timing.length = Length::Auto;
    cases.push(Case {
        name: "LTX auto duration",
        caps: ltx23(),
        req: r,
        gap: GapId::LtxAutoDuration,
    });

    for fps in [25, 48, 50] {
        let mut r = t2v("ltx", "x");
        r.timing.fps = Some(fps);
        cases.push(Case {
            name: "LTX fps",
            caps: ltx23(),
            req: r,
            gap: GapId::LtxFps,
        });
    }

    for task in [Task::A2V, Task::Extend, Task::Retake, Task::V2V] {
        let mut r = t2v("ltx", "x");
        r.task = task;
        cases.push(Case {
            name: "LTX endpoint",
            caps: ltx23(),
            req: r,
            gap: GapId::LtxEndpoint,
        });
    }

    let mut r = t2v("fasth3", "x");
    r.task = Task::I2V;
    r.keyframes = vec![Keyframe {
        at: Anchor::First,
        image: MediaRef::ProviderFile("mm_file://1".into()),
    }];
    cases.push(Case {
        name: "provider file",
        caps: h3(),
        req: r,
        gap: GapId::ProviderFiles,
    });

    let mut r = t2v("fasth3", "x");
    r.sampling.steps = Some(8);
    cases.push(Case {
        name: "H3 steps",
        caps: h3(),
        req: r,
        gap: GapId::PerRequestSteps,
    });

    for c in cases {
        let got = nego(&c.req, &c.caps);
        let e = got.expect_err(c.name);
        assert_eq!(e.kind, ErrorKind::Unsupported(c.gap), "{}: {e:?}", c.name);
        assert_eq!(e.http_status(), 400, "{}", c.name);
        // precheck refuses the same way, before any staging.
        assert_eq!(
            precheck(&c.req, &c.caps).unwrap_err().kind,
            e.kind,
            "{} precheck",
            c.name
        );
    }
}

// ---- canvas ---------------------------------------------------------------------------

#[test]
fn h3_aspect_canvases_match_resolve_canvas_size() {
    for (w, h) in [
        (16, 9),
        (9, 16),
        (1, 1),
        (4, 3),
        (3, 4),
        (21, 9),
        (4, 1),
        (1, 4),
        (3, 2),
        (2, 3),
    ] {
        let (eh, ew) = h3cfg::resolve_canvas_size(w as f64, h as f64).unwrap();
        let mut r = t2v("fasth3", "x");
        r.canvas = CanvasSpec::Aspect {
            ratio: Ratio::new(w, h),
            short_edge: 768,
        };
        let j = nego(&r, &h3()).unwrap();
        assert_eq!((j.width, j.height), (ew as u32, eh as u32), "{w}:{h}");
        // The generic short-edge generalization agrees at the 768 tier.
        assert_eq!(
            canvas_for_aspect(&CanvasCaps::h3(), w as f64 / h as f64, 768),
            (ew as u32, eh as u32),
            "{w}:{h}"
        );
    }
}

#[test]
fn h3_default_and_tiers() {
    let j = nego(&t2v("fasth3", "x"), &h3()).unwrap();
    assert_eq!(
        (j.width, j.height, j.num_frames, j.fps),
        (1344, 768, 124, 24)
    );
    assert_eq!(j.post, PostProcess::default());

    let mut r = t2v("fasth3", "x");
    r.canvas = CanvasSpec::Aspect {
        ratio: Ratio::R16_9,
        short_edge: 480,
    };
    let e = err_of(nego(&r, &h3()));
    assert_eq!(
        (e.kind, e.param.as_deref()),
        (ErrorKind::InvalidRequest, Some("resolution")),
        "480 before E3"
    );

    // Once a backend advertises the 480 tier (E3): 832x480 at 16:9 (fal §6).
    let mut caps = h3();
    caps.canvas.short_edges.push(480);
    let j = nego(&r, &caps).unwrap();
    assert_eq!((j.width, j.height), (832, 480));
    r.canvas = CanvasSpec::Aspect {
        ratio: Ratio::R9_16,
        short_edge: 480,
    };
    let j = nego(&r, &caps).unwrap();
    assert_eq!((j.width, j.height), (480, 832));
}

/// The opt-in 1080P tier: generated at the 1088 short edge within 1088x1920,
/// every 1088 side cropped to 1080 on delivery; the other tiers unchanged.
#[test]
fn h3_1080p_tier() {
    let mut caps = h3();
    caps.canvas = CanvasCaps {
        short_edges: vec![768, 480],
        ..CanvasCaps::h3()
    }
    .with_h3_1080p();
    assert_eq!(caps.canvas.short_edges, vec![768, 480, 1080]);
    let at = |ratio: Ratio, short_edge: u32| {
        let mut r = t2v("fasth3", "x");
        r.canvas = CanvasSpec::Aspect { ratio, short_edge };
        nego(&r, &caps).map(|j| (j.width, j.height, j.post.crop, j.output_size()))
    };
    // The default and the 768 / 480 tiers are as before.
    let j = nego(&t2v("fasth3", "x"), &caps).unwrap();
    assert_eq!((j.width, j.height, j.post.crop), (1344, 768, None));
    assert_eq!(
        at(Ratio::R16_9, 768).unwrap(),
        (1344, 768, None, (1344, 768))
    );
    assert_eq!(at(Ratio::R16_9, 480).unwrap(), (832, 480, None, (832, 480)));
    // 1080P.
    for (ratio, gen, out) in [
        (Ratio::R16_9, (1920, 1088), (1920, 1080)),
        (Ratio::R9_16, (1088, 1920), (1080, 1920)),
        (Ratio::new(1, 1), (1088, 1088), (1080, 1080)),
        (Ratio::new(4, 3), (1440, 1088), (1440, 1080)),
        (Ratio::new(3, 4), (1088, 1440), (1080, 1440)),
    ] {
        let (w, h, crop, delivered) = at(ratio, 1080).unwrap();
        assert_eq!(((w, h), delivered), (gen, out), "{ratio}");
        assert_eq!(crop, Some(out), "{ratio}");
        assert!(h3cfg::check_canvas_1080p(h as usize, w as usize).is_ok());
    }
    // 21:9 is capped by the pixel budget and not cropped.
    let (w, h, crop, _) = at(Ratio::new(21, 9), 1080).unwrap();
    assert!(
        w as usize * h as usize <= h3cfg::H3_MAX_PIXELS_1080P && crop.is_none(),
        "{w}x{h}"
    );
    // Exact sizes: 1920x1080 is padded to 1088 and cropped back; 1088x1920
    // canvases are taken as they are; within the trained budget nothing changes.
    let exact = |width: u32, height: u32| {
        let mut r = t2v("fasth3", "x");
        r.canvas = CanvasSpec::Exact { width, height };
        nego(&r, &caps).map(|j| (j.width, j.height, j.post.crop))
    };
    assert_eq!(exact(1920, 1080).unwrap(), (1920, 1088, Some((1920, 1080))));
    assert_eq!(exact(1080, 1920).unwrap(), (1088, 1920, Some((1080, 1920))));
    assert_eq!(exact(1920, 1088).unwrap(), (1920, 1088, None));
    assert_eq!(exact(1344, 768).unwrap(), (1344, 768, None));
    for (w, h) in [(1280, 720), (1952, 1088), (2560, 1440), (1921, 1080)] {
        let e = exact(w, h).unwrap_err();
        assert_eq!(
            (e.kind, e.param.as_deref()),
            (ErrorKind::InvalidRequest, Some("size")),
            "{w}x{h}"
        );
    }
    // Without the tier: 1080 is the H3Refine1080P gap, and 1920x1080 a size error.
    let mut r = t2v("fasth3", "x");
    r.canvas = CanvasSpec::Aspect {
        ratio: Ratio::R16_9,
        short_edge: 1080,
    };
    assert_eq!(
        err_of(nego(&r, &h3())).kind,
        ErrorKind::Unsupported(GapId::H3Refine1080P)
    );
    r.canvas = CanvasSpec::Exact {
        width: 1920,
        height: 1080,
    };
    assert_eq!(err_of(nego(&r, &h3())).param.as_deref(), Some("size"));
}

/// The 1080P tier's clip length: 5 s by default; 10 s with the
/// `h3_1080p_long` experimental flag; 768P keeps the whole 4..15 s grid.
#[test]
fn h3_1080p_length_cap_and_the_experimental_flag() {
    let mut caps = h3();
    caps.canvas = CanvasCaps::h3().with_h3_1080p();
    let req = |short_edge: u32, secs: f64| {
        let mut r = t2v("fasth3", "x");
        r.canvas = CanvasSpec::Aspect {
            ratio: Ratio::R16_9,
            short_edge,
        };
        r.timing = TimingSpec {
            length: Length::Seconds {
                value: secs,
                snap: Snap::AlignUp,
            },
            fps: None,
        };
        r
    };
    // Off (the default).
    assert_eq!(nego(&req(1080, 5.0), &caps).unwrap().num_frames, 124);
    let e = err_of(nego(&req(1080, 6.0), &caps));
    assert_eq!(
        (e.kind, e.param.as_deref()),
        (ErrorKind::InvalidRequest, Some("duration")),
        "{e:?}"
    );
    assert!(
        e.message.contains("limited to 5 s")
            && e.message.contains("experimental")
            && e.message.contains("h3_1080p_long"),
        "{}",
        e.message
    );
    assert!(precheck(&req(1080, 10.0), &caps).is_err());
    assert_eq!(nego(&req(768, 15.0), &caps).unwrap().num_frames, 362);
    // Exact 1920x1080 and a frame count are capped the same way.
    let mut r = req(1080, 5.0);
    r.canvas = CanvasSpec::Exact {
        width: 1920,
        height: 1080,
    };
    r.timing = TimingSpec {
        length: Length::Frames {
            value: 243,
            snap: Snap::Exact,
        },
        fps: None,
    };
    assert_eq!(err_of(nego(&r, &caps)).param.as_deref(), Some("num_frames"));
    // On.
    fastvideo_protocol::apply_feature_flags(&mut caps, &|f| {
        f == fastvideo_protocol::FLAG_H3_1080P_LONG
    });
    assert_eq!(nego(&req(1080, 10.0), &caps).unwrap().num_frames, 243);
    assert_eq!(nego(&r, &caps).unwrap().num_frames, 243);
    let e = err_of(nego(&req(1080, 11.0), &caps));
    assert!(
        e.message.contains("limited to 10 s") && !e.message.contains("experimental"),
        "{}",
        e.message
    );
    // Off again: idempotent.
    fastvideo_protocol::apply_feature_flags(&mut caps, &|_| false);
    assert!(nego(&req(1080, 10.0), &caps).is_err());
}

#[test]
fn h3_exact_canvas_uses_check_canvas() {
    let mut r = t2v("fasth3", "x");
    r.canvas = CanvasSpec::Exact {
        width: 1344,
        height: 768,
    };
    assert_eq!(nego(&r, &h3()).unwrap().width, 1344);
    for (w, h) in [(1000, 768), (1376, 768), (0, 768), (4096, 512)] {
        r.canvas = CanvasSpec::Exact {
            width: w,
            height: h,
        };
        let e = err_of(nego(&r, &h3()));
        assert_eq!(
            (e.kind, e.param.as_deref()),
            (ErrorKind::InvalidRequest, Some("size")),
            "{w}x{h}"
        );
    }
}

#[test]
fn aspect_out_of_range() {
    let mut r = t2v("fasth3", "x");
    r.canvas = CanvasSpec::Aspect {
        ratio: Ratio::new(5, 1),
        short_edge: 768,
    };
    assert_eq!(
        err_of(nego(&r, &h3())).param.as_deref(),
        Some("aspect_ratio")
    );
}

#[test]
fn ltx_pad_and_crop() {
    for ((w, h), (gw, gh)) in [
        ((1920, 1080), (1920, 1088)),
        ((1280, 720), (1280, 768)),
        ((3840, 2160), (3840, 2176)),
        ((1080, 1920), (1088, 1920)),
    ] {
        let mut r = t2v("ltx", "x");
        r.canvas = CanvasSpec::Exact {
            width: w,
            height: h,
        };
        let j = nego(&r, &ltx23()).unwrap();
        assert_eq!((j.width, j.height), (gw, gh), "{w}x{h}");
        assert_eq!(j.post.crop, Some((w, h)));
        assert_eq!(j.output_size(), (w, h));
    }
    // Already on the multiple: no crop.
    let mut r = t2v("ltx", "x");
    r.canvas = CanvasSpec::Exact {
        width: 1920,
        height: 1088,
    };
    assert_eq!(nego(&r, &ltx23()).unwrap().post.crop, None);
    // Aspect on a pad-and-crop model targets the exact size then pads.
    r.canvas = CanvasSpec::Aspect {
        ratio: Ratio::R16_9,
        short_edge: 1080,
    };
    let j = nego(&r, &ltx23()).unwrap();
    assert_eq!(
        ((j.width, j.height), j.post.crop),
        ((1920, 1088), Some((1920, 1080)))
    );
    // Default tier: 16:9 at 1080.
    let j = nego(&t2v("ltx", "x"), &ltx23()).unwrap();
    assert_eq!(j.output_size(), (1920, 1080));
    // Over the pixel budget.
    r.canvas = CanvasSpec::Exact {
        width: 7680,
        height: 4320,
    };
    assert_eq!(err_of(nego(&r, &ltx23())).param.as_deref(), Some("size"));
}

#[test]
fn wan_exact_canvas() {
    let mut r = t2v("fastwan", "x");
    r.canvas = CanvasSpec::Exact {
        width: 1280,
        height: 704,
    };
    let j = nego(&r, &fastwan()).unwrap();
    assert_eq!(((j.width, j.height), j.post.crop), ((1280, 704), None));
    r.canvas = CanvasSpec::Exact {
        width: 1280,
        height: 720,
    };
    assert_eq!(
        err_of(nego(&r, &fastwan())).param.as_deref(),
        Some("size"),
        "720 is not a multiple of 32"
    );
    let j = nego(&t2v("fastwan", "x"), &fastwan()).unwrap();
    assert_eq!(
        (j.width, j.height),
        (1248, 704),
        "16:9 at the 704 tier, capped by area and snapped"
    );
}

#[test]
fn aspect_canvas_stays_within_the_pixel_budget() {
    // FastWan 1.3B (832x480 budget, multiple 16): 16:9 at 480 once snapped
    // to 848x480, over the budget (seen through the fal 480P app).
    let c = CanvasCaps {
        aspect: (0.25, 4.0),
        max_area: 832 * 480,
        multiple: 16,
        pad_and_crop: false,
        hd: None,
        short_edges: vec![480],
    };
    assert_eq!(canvas_for_aspect(&c, 16.0 / 9.0, 480), (832, 480));
    assert_eq!(canvas_for_aspect(&c, 9.0 / 16.0, 480), (480, 832));
    for (w, h) in [
        (16u32, 9u32),
        (9, 16),
        (1, 1),
        (4, 3),
        (3, 4),
        (21, 9),
        (4, 1),
        (1, 4),
        (3, 2),
        (2, 3),
    ] {
        let (cw, ch) = canvas_for_aspect(&c, w as f64 / h as f64, 480);
        assert!(
            u64::from(cw) * u64::from(ch) <= c.max_area,
            "{w}:{h} -> {cw}x{ch}"
        );
        assert!(cw % 16 == 0 && ch % 16 == 0, "{w}:{h} -> {cw}x{ch}");
    }
}

#[test]
fn follow_image() {
    let mut r = t2v("fasth3", "x");
    r.task = Task::I2V;
    r.keyframes = vec![Keyframe {
        at: Anchor::First,
        image: url("https://e.x/f.png"),
    }];
    r.canvas = CanvasSpec::FollowImage { short_edge: 768 };
    let mut st = stage_all(&r);

    st.keyframes[0].1 = image("f.png", 1920, 1080);
    let j = negotiate(&r, &h3(), &st).unwrap();
    assert_eq!((j.width, j.height), (1344, 768));
    st.keyframes[0].1 = image("f.png", 1080, 1920);
    let j = negotiate(&r, &h3(), &st).unwrap();
    assert_eq!((j.width, j.height), (768, 1344));

    st.keyframes[0].1 = staged("image/png", None, "f.png");
    let e = negotiate(&r, &h3(), &st).unwrap_err();
    assert_eq!(e.kind, ErrorKind::UnsupportedMedia);

    // An image outside 1:4..4:1 is clamped to the range, and the note says so.
    st.keyframes[0].1 = image("f.png", 5000, 1000);
    let (j, notes) = negotiate_noted(&r, &h3(), &st).unwrap();
    assert_eq!((j.width, j.height), (2016, 512));
    assert!(
        notes[0].contains("clamped") && notes[0].contains("5000x1000"),
        "{notes:?}"
    );
    st.keyframes[0].1 = image("f.png", 100, 1000);
    let (j, notes) = negotiate_noted(&r, &h3(), &st).unwrap();
    assert_eq!((j.width, j.height), (512, 2016));
    assert!(notes[0].contains("clamped"), "{notes:?}");
    st.keyframes[0].1 = image("f.png", 1920, 1080);
    let (_, notes) = negotiate_noted(&r, &h3(), &st).unwrap();
    assert_eq!(
        notes,
        vec!["canvas: 1344x768 follows the input image (1920x1080)".to_owned()]
    );

    // FollowImage on T2V has no image.
    let mut t = t2v("fasth3", "x");
    t.canvas = CanvasSpec::FollowImage { short_edge: 768 };
    assert_eq!(
        err_of(nego(&t, &h3())).param.as_deref(),
        Some("aspect_ratio")
    );
    // precheck only checks the tier.
    assert!(precheck(&t, &h3()).is_ok());
    t.canvas = CanvasSpec::FollowImage { short_edge: 1440 };
    assert_eq!(
        precheck(&t, &h3()).unwrap_err().gap(),
        Some(GapId::H3Resolution2K)
    );
}

#[test]
fn follow_image_uses_first_image_reference_for_ref2v() {
    let mut r = t2v("fasth3", "x");
    r.task = Task::Ref2V;
    r.references = vec![
        Reference {
            kind: MediaKind::Audio,
            media: url("https://e.x/a.wav"),
        },
        Reference {
            kind: MediaKind::Image,
            media: url("https://e.x/a.png"),
        },
    ];
    r.canvas = CanvasSpec::FollowImage { short_edge: 768 };
    let mut st = stage_all(&r);
    st.references[1].1 = image("a.png", 720, 1280);
    let j = negotiate(&r, &h3_ref2va(), &st).unwrap();
    assert_eq!((j.width, j.height), (768, 1344));
}

// ---- tasks and inputs -------------------------------------------------------------------

#[test]
fn task_shapes() {
    let first = Keyframe {
        at: Anchor::First,
        image: url("https://e.x/f.png"),
    };
    let last = Keyframe {
        at: Anchor::Last,
        image: url("https://e.x/l.png"),
    };
    let img = Reference {
        kind: MediaKind::Image,
        media: url("https://e.x/r.png"),
    };
    let caps = h3_ref2va();
    let ok = |task, kfs: Vec<Keyframe>, refs: Vec<Reference>| {
        let mut r = t2v("fasth3", "x");
        r.task = task;
        r.keyframes = kfs;
        r.references = refs;
        nego(&r, &caps)
    };
    assert!(ok(Task::I2V, vec![first.clone()], vec![]).is_ok());
    assert!(ok(Task::Keyframes, vec![last.clone()], vec![]).is_ok());
    let j = ok(Task::Keyframes, vec![first.clone(), last.clone()], vec![]).unwrap();
    assert_eq!(
        j.keyframes.iter().map(|k| k.0).collect::<Vec<_>>(),
        vec![Anchor::First, Anchor::Last]
    );
    assert!(ok(Task::Ref2V, vec![], vec![img.clone()]).is_ok());

    for (task, kfs, refs) in [
        (Task::T2V, vec![first.clone()], vec![]),
        (Task::T2V, vec![], vec![img.clone()]),
        (Task::I2V, vec![], vec![]),
        (Task::I2V, vec![first.clone(), first.clone()], vec![]),
        (Task::I2V, vec![last.clone()], vec![]),
        (Task::Keyframes, vec![first.clone()], vec![]),
        (Task::Keyframes, vec![last.clone(), last.clone()], vec![]),
        (Task::Ref2V, vec![], vec![]),
        (Task::Ref2V, vec![first.clone()], vec![img.clone()]),
    ] {
        let e = ok(task, kfs, refs).unwrap_err();
        assert_eq!(
            (e.kind, e.param.as_deref()),
            (ErrorKind::InvalidRequest, Some("task")),
            "{task:?}"
        );
    }
}

#[test]
fn unsupported_task_without_gap_is_invalid() {
    let mut r = t2v("fastwan", "x");
    r.task = Task::I2V;
    r.keyframes = vec![Keyframe {
        at: Anchor::First,
        image: url("https://e.x/f.png"),
    }];
    let e = err_of(nego(&r, &fastwan()));
    assert_eq!(
        (e.kind, e.param.as_deref()),
        (ErrorKind::InvalidRequest, Some("task"))
    );
    assert!(e.message.contains("i2v"));
}

#[test]
fn empty_prompt_refused_for_t2v() {
    let e = err_of(nego(&t2v("fasth3", "  "), &h3()));
    assert_eq!(e.param.as_deref(), Some("prompt"));
}

#[test]
fn references_keep_order_and_limits() {
    let mk = |kind, i| Reference {
        kind,
        media: url(&format!("https://e.x/{i}")),
    };
    let mut r = t2v("fasth3", "x");
    r.task = Task::Ref2V;
    r.references = vec![
        mk(MediaKind::Audio, 0),
        mk(MediaKind::Image, 1),
        mk(MediaKind::Video, 2),
        mk(MediaKind::Image, 3),
    ];
    let j = nego(&r, &h3_ref2va()).unwrap();
    let kinds: Vec<_> = j.references.iter().map(|x| x.0).collect();
    assert_eq!(
        kinds,
        vec![
            MediaKind::Audio,
            MediaKind::Image,
            MediaKind::Video,
            MediaKind::Image
        ]
    );
    assert_eq!(j.references[2].1.to_str(), Some("/stage/ref2.mp4"));

    // 9 images + 3 videos = 12: ok. One more (audio) exceeds the total.
    r.references = (0..9)
        .map(|i| mk(MediaKind::Image, i))
        .chain((0..3).map(|i| mk(MediaKind::Video, 10 + i)))
        .collect();
    assert!(nego(&r, &h3_ref2va()).is_ok());
    r.references.push(mk(MediaKind::Audio, 20));
    let e = err_of(nego(&r, &h3_ref2va()));
    assert!(e.message.contains("in total"), "{}", e.message);
    r.references = (0..10).map(|i| mk(MediaKind::Image, i)).collect();
    assert!(err_of(nego(&r, &h3_ref2va()))
        .message
        .contains("reference images"));
    r.references = (0..4).map(|i| mk(MediaKind::Audio, i)).collect();
    assert_eq!(
        err_of(nego(&r, &h3_ref2va())).param.as_deref(),
        Some("references")
    );
}

#[test]
fn staged_inputs_must_match() {
    let mut r = t2v("fasth3", "x");
    r.task = Task::I2V;
    r.keyframes = vec![Keyframe {
        at: Anchor::First,
        image: url("https://e.x/f.png"),
    }];
    let e = negotiate(&r, &h3(), &StagedInputs::default()).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Internal);
    let mut st = stage_all(&r);
    st.keyframes[0].0 = Anchor::Last;
    assert_eq!(
        negotiate(&r, &h3(), &st).unwrap_err().kind,
        ErrorKind::Internal
    );
    let mut st = stage_all(&r);
    st.keyframes[0].1.mime = "video/mp4".into();
    let e = negotiate(&r, &h3(), &st).unwrap_err();
    assert_eq!(
        (e.kind, e.param.as_deref()),
        (ErrorKind::UnsupportedMedia, Some("image_url"))
    );
    // Unknown top-level types are left to ingestion.
    let mut st = stage_all(&r);
    st.keyframes[0].1.mime = "application/octet-stream".into();
    let j = negotiate(&r, &h3(), &st).unwrap();
    assert_eq!(j.keyframes, vec![(Anchor::First, "/stage/kf0.png".into())]);
}

// ---- knobs -------------------------------------------------------------------------------

#[test]
fn knobs_refused_not_dropped() {
    type Tweak = Box<dyn Fn(&mut GenerationRequest)>;
    let cases: Vec<(&str, Tweak)> = vec![
        (
            "guidance_scale",
            Box::new(|r| r.sampling.guidance = Some(1.0)),
        ),
        (
            "guidance_scale_2",
            Box::new(|r| r.sampling.guidance_2 = Some(1.0)),
        ),
        (
            "flow_shift",
            Box::new(|r| r.sampling.flow_shift = Some(3.0)),
        ),
        (
            "boundary_ratio",
            Box::new(|r| r.sampling.boundary_ratio = Some(0.9)),
        ),
        (
            "negative_prompt",
            Box::new(|r| r.negative_prompt = Some("blurry".into())),
        ),
    ];
    for (param, f) in &cases {
        let mut r = t2v("fasth3", "x");
        f(&mut r);
        let e = err_of(nego(&r, &h3()));
        assert_eq!(
            (e.kind, e.param.as_deref()),
            (ErrorKind::InvalidRequest, Some(*param))
        );
        // FastWan honours them all.
        let mut w = t2v("fastwan", "x");
        f(&mut w);
        assert!(nego(&w, &fastwan()).is_ok(), "{param}");
    }
    // An empty negative prompt is no request at all.
    let mut r = t2v("fasth3", "x");
    r.negative_prompt = Some(String::new());
    assert!(nego(&r, &h3()).is_ok());
    // LTX: steps honoured on a non-H3 family; boundary_ratio is not.
    let mut r = t2v("ltx", "x");
    r.sampling.steps = Some(30);
    assert_eq!(nego(&r, &ltx23()).unwrap().sampling.steps, Some(30));
    r.sampling.boundary_ratio = Some(0.5);
    assert_eq!(
        err_of(nego(&r, &ltx23())).param.as_deref(),
        Some("boundary_ratio")
    );
    // A non-H3 model without steps is InvalidRequest, not the H3 gap.
    let mut caps = fastwan();
    caps.knobs.steps = false;
    let mut w = t2v("fastwan", "x");
    w.sampling.steps = Some(4);
    assert_eq!(err_of(nego(&w, &caps)).kind, ErrorKind::InvalidRequest);
}

#[test]
fn knob_values_validated() {
    let mut w = t2v("fastwan", "x");
    w.sampling = SamplingOverrides {
        steps: Some(0),
        ..Default::default()
    };
    assert_eq!(
        err_of(nego(&w, &fastwan())).param.as_deref(),
        Some("num_inference_steps")
    );
    w.sampling = SamplingOverrides {
        guidance: Some(f32::NAN),
        ..Default::default()
    };
    assert_eq!(
        err_of(nego(&w, &fastwan())).param.as_deref(),
        Some("guidance_scale")
    );
    w.sampling = SamplingOverrides {
        flow_shift: Some(0.0),
        ..Default::default()
    };
    assert_eq!(
        err_of(nego(&w, &fastwan())).param.as_deref(),
        Some("flow_shift")
    );
    w.sampling = SamplingOverrides {
        boundary_ratio: Some(1.5),
        ..Default::default()
    };
    assert_eq!(
        err_of(nego(&w, &fastwan())).param.as_deref(),
        Some("boundary_ratio")
    );
    w.sampling = SamplingOverrides {
        steps: Some(8),
        guidance: Some(5.0),
        guidance_2: Some(3.0),
        flow_shift: Some(5.0),
        boundary_ratio: Some(0.875),
        ..Default::default()
    };
    assert_eq!(nego(&w, &fastwan()).unwrap().sampling, w.sampling);
    // The reference strengths belong to reference-to-video models only.
    for (s, param) in [
        (
            SamplingOverrides {
                reference_strength: Some(1.0),
                ..Default::default()
            },
            "reference_strength",
        ),
        (
            SamplingOverrides {
                reference_lora_strength: Some(1.0),
                ..Default::default()
            },
            "reference_lora_strength",
        ),
    ] {
        w.sampling = s;
        assert_eq!(err_of(nego(&w, &fastwan())).param.as_deref(), Some(param));
    }
}

#[test]
fn seed_handling() {
    let mut r = t2v("fasth3", "x");
    r.seed = Some(42);
    assert_eq!(nego(&r, &h3()).unwrap().seed, 42);
    r.seed = None;
    for _ in 0..32 {
        assert!(nego(&r, &h3()).unwrap().seed <= u32::MAX as u64);
    }
    let mut caps = h3();
    caps.knobs.seed = false;
    assert!(nego(&r, &caps).is_ok(), "a drawn seed is never refused");
    r.seed = Some(1);
    assert_eq!(err_of(nego(&r, &caps)).param.as_deref(), Some("seed"));
}

// ---- fps and audio --------------------------------------------------------------------

#[test]
fn fps_rules() {
    let mut r = t2v("fasth3", "x");
    r.timing.fps = Some(30);
    let e = err_of(nego(&r, &h3()));
    assert_eq!(
        (e.kind, e.param.as_deref()),
        (ErrorKind::InvalidRequest, Some("fps"))
    );
    let e = {
        let mut l = t2v("ltx", "x");
        l.timing.fps = Some(25);
        err_of(nego(&l, &ltx23()))
    };
    assert_eq!(
        (e.gap(), e.param.as_deref()),
        (Some(GapId::LtxFps), Some("fps"))
    );
    // Wan: container-only fps; frames from seconds use it.
    let mut w = t2v("fastwan", "x");
    w.timing.fps = Some(16);
    seconds(&mut w, 5.0);
    let j = nego(&w, &fastwan()).unwrap();
    assert_eq!((j.fps, j.num_frames), (16, 81));
}

#[test]
fn audio_plans() {
    let j = nego(&t2v("fasth3", "x"), &h3()).unwrap();
    assert_eq!(
        j.audio,
        AudioPlan::Native {
            rate: 32_000,
            channels: 2
        }
    );
    assert!(j.audio.has_audio() && !j.post.drop_audio);

    let mut l = t2v("ltx", "x");
    l.audio_out = AudioOut::Silent;
    let j = nego(&l, &ltx23()).unwrap();
    assert_eq!((j.audio, j.post.drop_audio), (AudioPlan::Drop, true));
    assert!(!j.audio.has_audio());

    let j = nego(&t2v("fastwan", "x"), &fastwan()).unwrap();
    assert_eq!(j.audio, AudioPlan::None);
    let mut w = t2v("fastwan", "x");
    w.audio_out = AudioOut::Silent;
    assert_eq!(nego(&w, &fastwan()).unwrap().audio, AudioPlan::None);
    w.audio_out = AudioOut::Sidecar;
    assert_eq!(err_of(nego(&w, &fastwan())).kind, ErrorKind::InvalidRequest);
    assert_eq!(nego(&w, &wan_sidecar()).unwrap().audio, AudioPlan::Sidecar);
    assert_eq!(
        nego(&t2v("wan_mm", "x"), &wan_sidecar()).unwrap().audio,
        AudioPlan::None
    );
    let mut h = t2v("fasth3", "x");
    h.audio_out = AudioOut::Sidecar;
    assert_eq!(
        err_of(nego(&h, &h3())).kind,
        ErrorKind::InvalidRequest,
        "native model has no sidecar"
    );

    // Input audio.
    let mut w = t2v("fastwan", "x");
    w.audio_in = Some(AudioInput {
        media: url("https://e.x/a.wav"),
        role: AudioRole::TargetSoundtrack,
        max_s: None,
    });
    assert_eq!(
        err_of(nego(&w, &fastwan())).param.as_deref(),
        Some("audio_url")
    );
    w.audio_in = Some(AudioInput {
        media: url("https://e.x/a.wav"),
        role: AudioRole::Drive,
        max_s: None,
    });
    assert_eq!(
        err_of(nego(&w, &fastwan())).param.as_deref(),
        Some("audio_url")
    );
    // A2V with driving audio passes once a model advertises A2V.
    let mut caps = ltx23();
    caps.tasks.insert(Task::A2V);
    let mut a = t2v("ltx", "x");
    a.task = Task::A2V;
    a.audio_in = Some(AudioInput {
        media: url("https://e.x/a.wav"),
        role: AudioRole::Drive,
        max_s: None,
    });
    let j = nego(&a, &caps).unwrap();
    assert_eq!(
        j.audio_in,
        Some((AudioRole::Drive, "/stage/audio.wav".into()))
    );
}

// ---- audio-to-video --------------------------------------------------------------------------

fn a2v_caps() -> ModelCaps {
    let mut c = ltx25();
    c.tasks.insert(Task::A2V);
    c.frames = FrameGrid::new(8, 1, 9, 481, 121);
    c.fps = FpsCaps {
        allowed: vec![24, 25, 48, 50],
        default: 24,
        container_only: false,
    };
    c
}

fn a2v_req(prompt: &str) -> GenerationRequest {
    let mut a = t2v("ltx", prompt);
    a.task = Task::A2V;
    a.audio_in = Some(AudioInput {
        media: url("https://e.x/a.wav"),
        role: AudioRole::Drive,
        max_s: None,
    });
    a
}

fn with_audio(req: &GenerationRequest, duration: Option<f64>, rate: Option<u32>) -> StagedInputs {
    let mut st = stage_all(req);
    let m = st.audio_in.as_mut().unwrap();
    m.probe.duration_s = duration;
    m.probe.audio_rate = rate;
    st
}

#[test]
fn a2v_takes_its_length_from_the_audio() {
    let c = a2v_caps();
    let a = a2v_req("a woman talks to the camera");
    // 5.2 s at 24 fps: 124.8 → the longest 8k+1 that fits, 121 (5.04 s).
    let j = negotiate(&a, &c, &with_audio(&a, Some(5.2), Some(44_100))).unwrap();
    assert_eq!((j.task, j.num_frames, j.fps), (Task::A2V, 121, 24));
    assert_eq!(
        j.audio_in,
        Some((AudioRole::Drive, "/stage/audio.wav".into()))
    );
    // The output carries the input audio, at its rate.
    assert_eq!(
        j.audio,
        AudioPlan::Native {
            rate: 44_100,
            channels: 2
        }
    );
    // Exactly 5 s: 120 frames fit, 113 is the grid value below.
    assert_eq!(
        negotiate(&a, &c, &with_audio(&a, Some(5.0), Some(48_000)))
            .unwrap()
            .num_frames,
        113
    );
    // 20 s: 480 → 473; at 25 fps 500 → the grid's 481 ceiling.
    assert_eq!(
        negotiate(&a, &c, &with_audio(&a, Some(20.0), Some(48_000)))
            .unwrap()
            .num_frames,
        473
    );
    let mut f25 = a.clone();
    f25.timing.fps = Some(25);
    assert_eq!(
        negotiate(&f25, &c, &with_audio(&f25, Some(20.0), Some(48_000)))
            .unwrap()
            .num_frames,
        481
    );
    // An explicit length must fit in the audio.
    let mut s4 = a.clone();
    seconds(&mut s4, 4.0);
    assert_eq!(
        negotiate(&s4, &c, &with_audio(&s4, Some(5.2), Some(44_100)))
            .unwrap()
            .num_frames,
        97
    );
    let mut s6 = a.clone();
    seconds(&mut s6, 6.0);
    assert_eq!(
        negotiate(&s6, &c, &with_audio(&s6, Some(5.2), Some(44_100)))
            .unwrap_err()
            .param
            .as_deref(),
        Some("duration")
    );
    // precheck cannot see the audio: the default length passes it.
    assert!(precheck(&a, &c).is_ok());
}

#[test]
fn a2v_validates_the_audio() {
    let c = a2v_caps();
    let a = a2v_req("x");
    let param = |st: StagedInputs| negotiate(&a, &c, &st).unwrap_err();
    for (d, r) in [
        (Some(1.5), Some(48_000)),
        (Some(25.0), Some(48_000)),
        (Some(8.0), Some(4_000)),
        (Some(8.0), Some(384_000)),
    ] {
        let e = param(with_audio(&a, d, r));
        assert_eq!(e.param.as_deref(), Some("audio_url"), "{d:?} {r:?}: {e:?}");
        assert_eq!(e.kind, ErrorKind::InvalidRequest);
    }
    // Container rounding: 20.02 s is 20 s.
    assert!(negotiate(&a, &c, &with_audio(&a, Some(20.02), Some(48_000))).is_ok());
    // An adapter's own ceiling (fal / LTX `pro`: 10 s).
    let mut pro = a.clone();
    pro.audio_in.as_mut().unwrap().max_s = Some(10);
    assert!(negotiate(&pro, &c, &with_audio(&pro, Some(10.0), Some(48_000))).is_ok());
    assert_eq!(
        negotiate(&pro, &c, &with_audio(&pro, Some(12.0), Some(48_000)))
            .unwrap_err()
            .param
            .as_deref(),
        Some("audio_url")
    );
    for (d, r) in [(None, Some(48_000)), (Some(8.0), None)] {
        let e = param(with_audio(&a, d, r));
        assert_eq!(
            (e.kind, e.param.as_deref()),
            (ErrorKind::UnsupportedMedia, Some("audio_url"))
        );
    }
    // An image as the audio is refused by type.
    let mut st = with_audio(&a, Some(8.0), Some(48_000));
    st.audio_in.as_mut().unwrap().mime = "image/png".into();
    assert_eq!(param(st).param.as_deref(), Some("audio_url"));
}

#[test]
fn a2v_inputs_prompt_and_canvas() {
    let c = a2v_caps();
    // No driving audio.
    let mut none = a2v_req("x");
    none.audio_in = None;
    assert_eq!(err_of(nego(&none, &c)).param.as_deref(), Some("audio_url"));
    // A soundtrack role is not a driving audio.
    let mut target = a2v_req("x");
    target.audio_in.as_mut().unwrap().role = AudioRole::TargetSoundtrack;
    assert_eq!(
        err_of(nego(&target, &c)).param.as_deref(),
        Some("audio_url")
    );
    // No image and no prompt.
    assert_eq!(
        err_of(nego(&a2v_req(" "), &c)).param.as_deref(),
        Some("prompt")
    );
    // With a first-frame image the prompt may be empty and the canvas
    // follows the image (portrait 1080x1920 → the 1080 tier, 1088 wide).
    let mut i = a2v_req("");
    i.keyframes = vec![Keyframe {
        at: Anchor::First,
        image: url("https://e.x/f.png"),
    }];
    let mut st = stage_all(&i);
    st.keyframes[0].1 = image("kf0.png", 1080, 1920);
    let j = negotiate(&i, &c, &st).unwrap();
    assert_eq!(j.keyframes.len(), 1);
    assert_eq!(j.output_size(), (1080, 1920));
    // The LTX API default: 1920x1080, 1080x1920 for a portrait image.
    let mut o = i.clone();
    o.canvas = CanvasSpec::Oriented {
        width: 1920,
        height: 1080,
    };
    assert_eq!(negotiate(&o, &c, &st).unwrap().output_size(), (1080, 1920));
    let mut land = stage_all(&o);
    land.keyframes[0].1 = image("kf0.png", 832, 480);
    assert_eq!(
        negotiate(&o, &c, &land).unwrap().output_size(),
        (1920, 1080)
    );
    let mut no_image = a2v_req("x");
    no_image.canvas = CanvasSpec::Oriented {
        width: 1920,
        height: 1080,
    };
    let j = negotiate(&no_image, &c, &stage_all(&no_image)).unwrap();
    assert_eq!(
        (j.width, j.height, j.output_size()),
        (1920, 1088, (1920, 1080))
    );
    // A last frame needs a first one; references are not inputs of A2V.
    let mut last = a2v_req("x");
    last.keyframes = vec![Keyframe {
        at: Anchor::Last,
        image: url("https://e.x/l.png"),
    }];
    assert_eq!(err_of(nego(&last, &c)).param.as_deref(), Some("task"));
    let mut fl = i.clone();
    fl.keyframes.push(Keyframe {
        at: Anchor::Last,
        image: url("https://e.x/l.png"),
    });
    assert!(nego(&fl, &c).is_ok());
    let mut refs = a2v_req("x");
    refs.references = vec![Reference {
        kind: MediaKind::Image,
        media: url("https://e.x/r.png"),
    }];
    assert_eq!(err_of(nego(&refs, &c)).param.as_deref(), Some("task"));
    // A model without A2V: LTX answers the endpoint gap, others the task.
    assert_eq!(
        gap_of(nego(&a2v_req("x"), &ltx23())),
        Some(GapId::LtxEndpoint)
    );
    assert_eq!(
        err_of(nego(&a2v_req("x"), &h3())).param.as_deref(),
        Some("task")
    );
}

// ---- rule order, precheck, model resolution -----------------------------------------------

#[test]
fn rule_order_task_before_canvas_before_frames() {
    let mut r = t2v("ltx", "x");
    r.task = Task::Keyframes;
    r.keyframes = vec![Keyframe {
        at: Anchor::Last,
        image: url("https://e.x/l.png"),
    }];
    r.canvas = CanvasSpec::Exact {
        width: 100,
        height: 1000,
    };
    r.timing.length = Length::Auto;
    assert_eq!(gap_of(nego(&r, &ltx23())), Some(GapId::LtxKeyframes));
    r.task = Task::T2V;
    r.keyframes.clear();
    assert_eq!(err_of(nego(&r, &ltx23())).param.as_deref(), Some("size"));
    r.canvas = CanvasSpec::ModelDefault;
    assert_eq!(gap_of(nego(&r, &ltx23())), Some(GapId::LtxAutoDuration));
}

#[test]
fn precheck_matches_negotiate_on_success() {
    let mut r = t2v("fasth3", "x");
    seconds(&mut r, 10.0);
    r.seed = Some(3);
    assert!(precheck(&r, &h3()).is_ok());
    let j = nego(&r, &h3()).unwrap();
    assert_eq!(
        (
            j.model.as_str(),
            j.task,
            j.prompt.as_str(),
            j.negative_prompt.as_str(),
            j.seed
        ),
        ("fasth3", Task::T2V, "x", "", 3)
    );
    assert!((j.duration_s() - 243.0 / 24.0).abs() < 1e-9);
}

#[test]
fn resolve_model_through_aliases() {
    let models = [h3(), ltx23(), fastwan()];
    let aliases: BTreeMap<String, String> = [
        ("MiniMax-H3".to_string(), "fasth3".to_string()),
        ("MiniMax-H3-Max".to_string(), "fasth3".to_string()),
        ("ltx-2-3-fast".to_string(), "ltx2_distilled_23".to_string()),
    ]
    .into_iter()
    .collect();
    let look = |n: &str| aliases.get(n).cloned();
    assert_eq!(
        resolve_model("MiniMax-H3-Max", look, &models)
            .unwrap()
            .id
            .as_str(),
        "fasth3"
    );
    assert_eq!(
        resolve_model("ltx-2-3-fast", look, &models)
            .unwrap()
            .id
            .as_str(),
        "ltx2_distilled_23"
    );
    assert_eq!(
        resolve_model("fastwan", look, &models).unwrap().id.as_str(),
        "fastwan"
    );
    assert_eq!(
        resolve_model("FastWan2.2-TI2V-5B", look, &models)
            .unwrap()
            .id
            .as_str(),
        "fastwan"
    );
    let e = resolve_model("ltx-2-fast", look, &models).unwrap_err();
    assert_eq!(
        (e.kind, e.param.as_deref()),
        (ErrorKind::InvalidRequest, Some("model"))
    );
    // Works over a HashMap's values too (the engine's CapabilityTable).
    let table: std::collections::HashMap<ModelId, ModelCaps> =
        models.iter().map(|m| (m.id.clone(), m.clone())).collect();
    assert!(resolve_model("MiniMax-H3", look, table.values()).is_ok());
}

// ---- model tiers (design §0.3) ----------------------------------------------------

/// A max H3, a turbo FastH3, a max LTX-2.5 and an untiered LTX-2.3.
fn tiered() -> Vec<ModelCaps> {
    let mut h3max = ModelCaps::h3("h3_base", true).with_tier(Tier::Max, "h3-full");
    h3max.served_names = vec!["h3-max".into(), "MiniMax-H3-Max".into()];
    let mut h3turbo = ModelCaps::h3("fasth3", false).with_tier(Tier::Turbo, "fasth3-4step-vsa");
    h3turbo.served_names = vec!["h3-turbo".into(), "MiniMax-H3-Turbo".into()];
    let mut ltxmax = ltx25().with_tier(Tier::Max, "ltx25-full");
    ltxmax.served_names = vec!["ltx-2-5-pro".into()];
    vec![h3max, h3turbo, ltxmax, ltx23()]
}

#[test]
fn tiers_resolve_by_name_and_by_tier() {
    let models = tiered();
    let none = |_: &str| None;
    for (name, id) in [
        ("h3-max", "h3_base"),
        ("MiniMax-H3-Max", "h3_base"),
        ("h3-turbo", "fasth3"),
        ("MiniMax-H3-Turbo", "fasth3"),
        ("ltx-2-5-pro", "ltx2_distilled_25"),
    ] {
        assert_eq!(resolve_model(name, none, &models).unwrap().id.as_str(), id);
    }
    // A configured alias can route a public tier name to an engine id.
    let alias = |n: &str| (n == "ltx-turbo").then(|| "ltx2_distilled_23".to_owned());
    assert_eq!(
        resolve_model("ltx-turbo", alias, &models)
            .unwrap()
            .id
            .as_str(),
        "ltx2_distilled_23"
    );

    for (family, tier, id) in [
        (Family::H3, Tier::Max, "h3_base"),
        (Family::H3, Tier::Turbo, "fasth3"),
        (Family::Ltx2, Tier::Max, "ltx2_distilled_25"),
    ] {
        assert_eq!(resolve_tier(family, tier, &models).unwrap().id.as_str(), id);
    }
    // ltx23 is untiered, so no LTX turbo is served.
    let e = resolve_tier(Family::Ltx2, Tier::Turbo, &models).unwrap_err();
    assert_eq!(
        (e.kind, e.param.as_deref()),
        (ErrorKind::InvalidRequest, Some("model"))
    );
    assert!(e.message.contains("turbo"), "{}", e.message);
}

#[test]
fn resolved_job_carries_tier_and_recipe() {
    let models = tiered();
    let j = nego(&t2v("h3-turbo", "a cat"), &models[1]).unwrap();
    assert_eq!(j.tier, Some(Tier::Turbo));
    assert_eq!(j.recipe.as_deref(), Some("fasth3-4step-vsa"));
    let j = nego(&t2v("fasth3", "a cat"), &h3()).unwrap();
    assert_eq!((j.tier, j.recipe), (None, None));
}

// ---- H3 reference-to-video (docs/ports/h3-ref2v.md) --------------------------------

fn h3_tier(id: &str, ref2va_only: bool, tier: Tier) -> ModelCaps {
    let mut c = ModelCaps::h3(id, ref2va_only);
    if ref2va_only {
        c.tasks = [Task::Ref2V].into_iter().collect();
    }
    c.tier = Some(tier);
    c
}

fn image_ref(u: &str) -> Reference {
    Reference {
        kind: MediaKind::Image,
        media: url(u),
    }
}

#[test]
fn ref2v_routes_to_the_tier_companion() {
    let base = h3_tier("sol-h3", false, Tier::Max);
    let companion = h3_tier("h3-ref2v-max", true, Tier::Max);
    let turbo = h3_tier("fasth3", false, Tier::Turbo);
    let untiered = ModelCaps::h3("plain", false);
    let models = [
        companion.clone(),
        base.clone(),
        turbo.clone(),
        untiered.clone(),
    ];
    // The tier resolves to its text-to-video model even when the companion
    // comes first.
    assert_eq!(
        resolve_tier(Family::H3, Tier::Max, &models).unwrap().id,
        base.id
    );
    assert_eq!(route_task(&base, Task::Ref2V, &models).id, companion.id);
    assert_eq!(route_task(&base, Task::T2V, &models).id, base.id);
    // No companion at that tier, or an untiered model: unchanged, so
    // negotiate reports the gap.
    assert_eq!(route_task(&turbo, Task::Ref2V, &models).id, turbo.id);
    assert_eq!(route_task(&untiered, Task::Ref2V, &models).id, untiered.id);
    let mut r = t2v("h3-max", "x");
    r.task = Task::Ref2V;
    r.references = vec![image_ref("https://e.x/r.png")];
    assert_eq!(gap_of(nego(&r, &turbo)), Some(GapId::H3Ref2vaNotLoaded));
    assert!(nego(&r, &companion).is_ok());
}

#[test]
fn ref2v_clip_lengths_follow_the_minimax_limits() {
    let caps = h3_ref2va();
    let clip = |kind: MediaKind, secs: f64, i: usize| {
        let (mime, name) = match kind {
            MediaKind::Video => ("video/mp4", format!("v{i}.mp4")),
            _ => ("audio/wav", format!("a{i}.wav")),
        };
        let mut m = staged(
            mime,
            (kind == MediaKind::Video).then_some((1280, 720)),
            &name,
        );
        m.probe.duration_s = Some(secs);
        (kind, m)
    };
    let run = |clips: Vec<(MediaKind, StagedMedia)>| {
        let mut r = t2v("fasth3", "x");
        r.task = Task::Ref2V;
        r.references = clips
            .iter()
            .map(|(k, _)| Reference {
                kind: *k,
                media: url("https://e.x/c"),
            })
            .collect();
        let staged = StagedInputs {
            references: clips,
            ..StagedInputs::default()
        };
        negotiate(&r, &caps, &staged)
    };
    assert!(run(vec![
        clip(MediaKind::Video, 5.0, 0),
        clip(MediaKind::Audio, 15.02, 1)
    ])
    .is_ok());
    assert!(run(vec![
        clip(MediaKind::Video, 7.5, 0),
        clip(MediaKind::Video, 7.5, 1)
    ])
    .is_ok());
    for bad in [
        vec![clip(MediaKind::Video, 1.5, 0)],
        vec![clip(MediaKind::Video, 16.0, 0)],
        vec![
            clip(MediaKind::Video, 8.0, 0),
            clip(MediaKind::Video, 8.0, 1),
        ],
        vec![
            clip(MediaKind::Video, 4.0, 0),
            clip(MediaKind::Audio, 9.0, 1),
            clip(MediaKind::Audio, 9.0, 2),
        ],
    ] {
        let e = run(bad).unwrap_err();
        assert_eq!(
            (e.kind, e.param.as_deref()),
            (ErrorKind::InvalidRequest, Some("references"))
        );
    }
}

#[test]
fn ref2v_adaptive_canvas_follows_the_first_image_else_the_first_video() {
    let caps = h3_ref2va();
    let mut r = t2v("fasth3", "x");
    r.task = Task::Ref2V;
    r.canvas = CanvasSpec::FollowImage { short_edge: 768 };
    r.references = vec![
        Reference {
            kind: MediaKind::Video,
            media: url("https://e.x/v.mp4"),
        },
        image_ref("https://e.x/i.png"),
    ];
    let mut staged = stage_all(&r);
    staged.references[1].1 = image("i.png", 768, 1344);
    let j = negotiate(&r, &caps, &staged).unwrap();
    assert!(
        j.height > j.width,
        "the portrait image wins over the landscape video"
    );
    r.references.truncate(1);
    staged.references.truncate(1);
    let j = negotiate(&r, &caps, &staged).unwrap();
    assert!(
        j.width > j.height,
        "video only: the video's landscape canvas"
    );
}

// ---- image-conditioned requests with no size follow the image -----------------------

fn i2v_default(model: &str) -> GenerationRequest {
    let mut r = t2v(model, "x");
    r.task = Task::I2V;
    r.keyframes = vec![Keyframe {
        at: Anchor::First,
        image: url("https://e.x/f.png"),
    }];
    r
}

fn with_first(r: &GenerationRequest, w: u32, h: u32) -> StagedInputs {
    let mut st = stage_all(r);
    st.keyframes[0].1 = image("f.png", w, h);
    st
}

#[test]
fn model_default_i2v_follows_the_image() {
    let r = i2v_default("fasth3");
    assert_eq!(
        effective_canvas(&r, &h3()),
        CanvasSpec::FollowImage { short_edge: 768 }
    );
    assert!(precheck(&r, &h3()).is_ok());
    for ((w, h), want) in [
        ((1920, 1080), (1344, 768)),
        ((1080, 1920), (768, 1344)),
        ((1024, 1024), (768, 768)),
        ((1080, 1350), (768, 960)),
        ((6000, 1000), (2016, 512)),
    ] {
        let j = negotiate(&r, &h3(), &with_first(&r, w, h)).unwrap();
        assert_eq!((j.width, j.height), want, "{w}x{h}");
    }
    // Keyframes with only a last frame follow that frame.
    let mut k = t2v("fasth3", "x");
    k.task = Task::Keyframes;
    k.keyframes = vec![Keyframe {
        at: Anchor::Last,
        image: url("https://e.x/l.png"),
    }];
    let j = negotiate(&k, &h3(), &with_first(&k, 720, 1280)).unwrap();
    assert!(j.height > j.width);
    // Text-to-video keeps 16:9.
    let j = nego(&t2v("fasth3", "x"), &h3()).unwrap();
    assert_eq!((j.width, j.height), (1344, 768));
    // An explicit aspect or size wins over the image.
    let mut e = r.clone();
    e.canvas = CanvasSpec::Aspect {
        ratio: Ratio::R16_9,
        short_edge: 768,
    };
    let j = negotiate(&e, &h3(), &with_first(&e, 1080, 1920)).unwrap();
    assert_eq!((j.width, j.height), (1344, 768));
    e.canvas = CanvasSpec::Exact {
        width: 960,
        height: 960,
    };
    let j = negotiate(&e, &h3(), &with_first(&e, 1080, 1920)).unwrap();
    assert_eq!((j.width, j.height), (960, 960));
}

#[test]
fn model_default_ltx_i2v_follows_the_image_within_the_budget() {
    let mut caps = ltx23();
    caps.tasks.insert(Task::Keyframes);
    let mut r = i2v_default("ltx");
    r.timing.length = Length::Frames {
        value: 145,
        snap: Snap::Exact,
    };
    for ((w, h), gen, out) in [
        ((1920, 1080), (1920, 1088), (1920, 1080)),
        ((1080, 1920), (1088, 1920), (1080, 1920)),
        ((1000, 1000), (1088, 1088), (1080, 1080)),
        ((1080, 1350), (1088, 1408), (1080, 1350)),
    ] {
        let j = negotiate(&r, &caps, &with_first(&r, w, h)).unwrap();
        assert_eq!(
            ((j.width, j.height), j.output_size()),
            (gen, out),
            "{w}x{h}"
        );
    }
    // 4:1 at the 2160 tier would be 8640x2160: scaled into the pixel budget.
    r.canvas = CanvasSpec::FollowImage { short_edge: 2160 };
    let (j, notes) = negotiate_noted(&r, &caps, &with_first(&r, 8000, 1000)).unwrap();
    assert!(u64::from(j.width) * u64::from(j.height) <= caps.canvas.max_area);
    assert_eq!((j.width % 64, j.height % 64), (0, 0));
    let (ow, oh) = j.output_size();
    assert!(
        (f64::from(ow) / f64::from(oh) - 4.0).abs() < 0.1,
        "{ow}x{oh}"
    );
    assert!(notes[0].contains("clamped"), "{notes:?}");
}

#[test]
fn model_default_ref2v_follows_the_image_on_h3_only() {
    let mut r = t2v("fasth3", "x");
    r.task = Task::Ref2V;
    r.references = vec![image_ref("https://e.x/r.png")];
    let mut st = stage_all(&r);
    st.references[0].1 = image("r.png", 720, 1280);
    let j = negotiate(&r, &h3_ref2va(), &st).unwrap();
    assert_eq!((j.width, j.height), (768, 1344));
    // Video-only references keep the 16:9 default.
    r.references = vec![Reference {
        kind: MediaKind::Video,
        media: url("https://e.x/v.mp4"),
    }];
    assert_eq!(effective_canvas(&r, &h3_ref2va()), CanvasSpec::ModelDefault);
    // LTX reference-to-video: the reference is a sheet, not a frame.
    let mut ltx = ltx23();
    ltx.tasks = [Task::Ref2V].into_iter().collect();
    r.references = vec![image_ref("https://e.x/r.png")];
    assert_eq!(effective_canvas(&r, &ltx), CanvasSpec::ModelDefault);
}

// ---- retake / extend -------------------------------------------------------------------------

fn edit_caps() -> ModelCaps {
    let mut c = a2v_caps();
    c.tasks.insert(Task::Retake);
    c.tasks.insert(Task::Extend);
    c
}

fn edit_req(op: EditOp) -> GenerationRequest {
    let mut r = t2v("ltx", "the car turns left");
    r.task = match op {
        EditOp::Retake { .. } => Task::Retake,
        EditOp::Extend { .. } => Task::Extend,
    };
    r.edit = Some(VideoEdit {
        video: url("https://e.x/v.mp4"),
        op,
    });
    r
}

fn with_source(req: &GenerationRequest, src: StagedMedia) -> StagedInputs {
    let mut st = stage_all(req);
    st.video_in = Some(src);
    st
}

fn retake(start_s: f64, duration_s: f64, mode: RetakeMode) -> GenerationRequest {
    edit_req(EditOp::Retake {
        start_s,
        duration_s,
        mode,
    })
}

fn extend(duration_s: f64, at: ExtendAt, context_s: Option<f64>) -> GenerationRequest {
    edit_req(EditOp::Extend {
        duration_s,
        at,
        context_s,
    })
}

#[test]
fn retake_follows_the_source() {
    let c = edit_caps();
    let r = retake(1.0, 2.0, RetakeMode::ReplaceAudioAndVideo);
    // 768x512, 121 frames at 24 fps with audio: the window is the whole clip.
    let j = negotiate(
        &r,
        &c,
        &with_source(&r, source_video(768, 512, 24.0, 121, true)),
    )
    .unwrap();
    assert_eq!(
        (j.width, j.height, j.num_frames, j.fps),
        (768, 512, 121, 24)
    );
    let e = j.edit.as_ref().unwrap();
    assert_eq!(
        (e.window_start, e.window_frames, e.source_audio),
        (0, 121, true)
    );
    assert_eq!(
        e.op,
        ResolvedEditOp::Retake {
            start_s: 1.0,
            end_s: 3.0,
            video: true,
            audio: true
        }
    );
    assert_eq!(j.output_frames(), 121);
    // 1080p at 30 fps, 125 frames: 1920x1056, 121 frames (the last 4 dropped),
    // the window clamped to the clip.
    let r = retake(3.0, 20.0, RetakeMode::ReplaceVideo);
    let (j, notes) = negotiate_noted(
        &r,
        &c,
        &with_source(&r, source_video(1920, 1080, 30.0, 125, true)),
    )
    .unwrap();
    assert_eq!(
        (j.width, j.height, j.num_frames, j.fps),
        (1920, 1056, 121, 30)
    );
    assert_eq!(
        j.edit.as_ref().unwrap().op,
        ResolvedEditOp::Retake {
            start_s: 3.0,
            end_s: 121.0 / 30.0,
            video: true,
            audio: false
        }
    );
    assert!(notes.iter().any(|n| n.contains("dropped")), "{notes:?}");
    // 29.97 fps is written at 30 fps, the model runs at the exact rate.
    let j = negotiate(
        &r,
        &c,
        &with_source(&r, source_video(640, 360, 30000.0 / 1001.0, 97, false)),
    )
    .unwrap();
    assert_eq!((j.width, j.height, j.fps), (640, 352, 30));
    assert!((j.edit.unwrap().source_fps - 29.97).abs() < 1e-2);
    // 4K is scaled into the one-stage budget; an exact size can only shrink.
    let j = negotiate(
        &r,
        &c,
        &with_source(&r, source_video(3840, 2160, 24.0, 97, true)),
    )
    .unwrap();
    assert!(u64::from(j.width * j.height) <= EDIT_MAX_PIXELS && j.width.is_multiple_of(32));
    let mut small = r.clone();
    small.canvas = CanvasSpec::Exact {
        width: 1920,
        height: 1080,
    };
    let j = negotiate(
        &small,
        &c,
        &with_source(&small, source_video(768, 512, 24.0, 97, true)),
    )
    .unwrap();
    assert_eq!((j.width, j.height), (768, 512));
}

#[test]
fn retake_refusals_name_what_is_valid() {
    let c = edit_caps();
    let src = || source_video(768, 512, 24.0, 121, true);
    let refuse =
        |r: GenerationRequest, s: StagedMedia| negotiate(&r, &c, &with_source(&r, s)).unwrap_err();
    // Past the end, too long a source, too short, a bad rate.
    let e = refuse(retake(5.1, 2.0, RetakeMode::default()), src());
    assert_eq!(e.param.as_deref(), Some("start_time"));
    let e = refuse(
        retake(0.0, 2.0, RetakeMode::default()),
        source_video(768, 512, 24.0, 600, true),
    );
    assert!(e.message.contains("at most 505 frames"), "{}", e.message);
    let e = refuse(
        retake(0.0, 2.0, RetakeMode::default()),
        source_video(768, 512, 24.0, 8, true),
    );
    assert!(e.message.contains("at least 9 frames"), "{}", e.message);
    let e = refuse(
        retake(0.0, 2.0, RetakeMode::default()),
        source_video(768, 512, 120.0, 121, true),
    );
    assert_eq!(e.param.as_deref(), Some("video_url"));
    // Bad numbers, a length or fps set, a missing or mistyped video.
    assert_eq!(
        err_of(nego(&retake(0.0, 1.0, RetakeMode::default()), &c))
            .param
            .as_deref(),
        Some("duration")
    );
    assert_eq!(
        err_of(nego(&retake(-1.0, 2.0, RetakeMode::default()), &c))
            .param
            .as_deref(),
        Some("start_time")
    );
    let mut r = retake(0.0, 2.0, RetakeMode::default());
    r.timing.fps = Some(24);
    assert_eq!(err_of(nego(&r, &c)).param.as_deref(), Some("fps"));
    let mut r = retake(0.0, 2.0, RetakeMode::default());
    seconds(&mut r, 4.0);
    assert_eq!(err_of(nego(&r, &c)).param.as_deref(), Some("duration"));
    let mut r = retake(0.0, 2.0, RetakeMode::default());
    r.edit = None;
    assert_eq!(
        precheck(&r, &c).unwrap_err().param.as_deref(),
        Some("video_url")
    );
    let r = retake(0.0, 2.0, RetakeMode::default());
    let mut st = with_source(&r, src());
    st.video_in.as_mut().unwrap().mime = "image/png".into();
    assert_eq!(
        negotiate(&r, &c, &st).unwrap_err().param.as_deref(),
        Some("video_url")
    );
    // A model without the edits answers the LTX endpoint gap.
    assert_eq!(
        gap_of(nego(&retake(0.0, 2.0, RetakeMode::default()), &ltx25())),
        Some(GapId::LtxEndpoint)
    );
    // A source video on another task is refused.
    let mut t = t2v("ltx", "x");
    t.edit = retake(0.0, 2.0, RetakeMode::default()).edit;
    assert_eq!(
        precheck(&t, &c).unwrap_err().param.as_deref(),
        Some("video_url")
    );
}

#[test]
fn retake_takes_new_window_audio_with_replace_video() {
    let c = edit_caps();
    let mut r = retake(1.0, 2.0, RetakeMode::ReplaceVideo);
    r.audio_in = Some(AudioInput {
        media: url("https://e.x/dub.wav"),
        role: AudioRole::Dub,
        max_s: None,
    });
    let mut st = with_source(&r, source_video(768, 512, 24.0, 121, true));
    st.audio_in.as_mut().unwrap().probe.duration_s = Some(2.0);
    let j = negotiate(&r, &c, &st).unwrap();
    assert_eq!(j.audio_in.as_ref().map(|a| a.0), Some(AudioRole::Dub));
    // Shorter than the window, or on another mode.
    st.audio_in.as_mut().unwrap().probe.duration_s = Some(1.5);
    assert_eq!(
        negotiate(&r, &c, &st).unwrap_err().param.as_deref(),
        Some("audio_url")
    );
    let mut both = r.clone();
    both.edit = retake(1.0, 2.0, RetakeMode::ReplaceAudioAndVideo).edit;
    assert_eq!(
        precheck(&both, &c).unwrap_err().param.as_deref(),
        Some("retake_mode")
    );
    // A dub is a retake input only.
    let mut x = extend(2.0, ExtendAt::End, None);
    x.audio_in = r.audio_in.clone();
    assert!(precheck(&x, &c).is_err());
}

#[test]
fn extend_adds_whole_latent_frames_and_keeps_the_rest_of_the_source() {
    let c = edit_caps();
    // 5 s at 24 fps (120 frames) after a 121-frame source: all of it fits.
    let r = extend(5.0, ExtendAt::End, None);
    let j = negotiate(
        &r,
        &c,
        &with_source(&r, source_video(768, 512, 24.0, 121, true)),
    )
    .unwrap();
    assert_eq!(j.num_frames, 241);
    let e = j.edit.as_ref().unwrap();
    assert_eq!((e.window_start, e.window_frames), (0, 121));
    assert_eq!(
        e.op,
        ResolvedEditOp::Extend {
            frames: 120,
            at: ExtendAt::End
        }
    );
    assert_eq!(
        (e.prefix_frames(), e.suffix_frames(), j.output_frames()),
        (0, 0, 241)
    );
    // A 20 s source with 5 s more: the context is the last 385 frames that
    // fit in 505, the first 95 source frames are copied in front.
    let r = extend(5.0, ExtendAt::End, None);
    let j = negotiate(
        &r,
        &c,
        &with_source(&r, source_video(768, 512, 24.0, 480, true)),
    )
    .unwrap();
    let e = j.edit.as_ref().unwrap();
    assert_eq!(
        (e.window_start, e.window_frames, j.num_frames),
        (95, 385, 505)
    );
    assert_eq!(j.output_frames(), 480 + 120);
    // 20 s more at 24 fps keeps 25 frames of context (fal / the LTX API: 505).
    let r = extend(20.0, ExtendAt::End, None);
    let j = negotiate(
        &r,
        &c,
        &with_source(&r, source_video(768, 512, 24.0, 121, true)),
    )
    .unwrap();
    assert_eq!(
        (j.edit.as_ref().unwrap().window_frames, j.num_frames),
        (25, 505)
    );
    // An explicit context, extended at the start: the rest follows the clip.
    let r = extend(2.0, ExtendAt::Start, Some(3.0));
    let j = negotiate(
        &r,
        &c,
        &with_source(&r, source_video(768, 512, 25.0, 250, false)),
    )
    .unwrap();
    let e = j.edit.as_ref().unwrap();
    // 2 s at 25 fps = 50 → 56 frames; 3 s = 75 → 73 frames of context.
    assert_eq!(
        (e.window_start, e.window_frames, j.num_frames),
        (0, 73, 129)
    );
    assert_eq!(
        (e.prefix_frames(), e.suffix_frames(), j.output_frames()),
        (0, 177, 56 + 250)
    );
    assert_eq!(
        e.op,
        ResolvedEditOp::Extend {
            frames: 56,
            at: ExtendAt::Start
        }
    );
    // Refusals: no room for context (20 s at 25 fps is 504 frames), bad
    // context, short or long sources.
    let r = extend(20.0, ExtendAt::End, None);
    let e = negotiate(
        &r,
        &c,
        &with_source(&r, source_video(768, 512, 25.0, 121, true)),
    )
    .unwrap_err();
    assert_eq!(e.param.as_deref(), Some("duration"));
    assert!(e.message.contains("at most"), "{}", e.message);
    assert_eq!(
        err_of(nego(&extend(2.0, ExtendAt::End, Some(0.5)), &c))
            .param
            .as_deref(),
        Some("context")
    );
    let r = extend(2.0, ExtendAt::End, None);
    let e = negotiate(
        &r,
        &c,
        &with_source(&r, source_video(768, 512, 24.0, 5, true)),
    )
    .unwrap_err();
    assert!(e.message.contains("at least 9 frames"), "{}", e.message);
    let e = negotiate(
        &r,
        &c,
        &with_source(&r, source_video(768, 512, 24.0, 24 * 61, true)),
    )
    .unwrap_err();
    assert!(e.message.contains("at most 60 s"), "{}", e.message);
}

// ---- Open-H3-Regenerate-2K ----------------------------------------------------------

/// The served variant's caps (`families/h3.toml` h3-regen-2k): regen only,
/// one draft video, 124 frames, the 1440-short-edge canvas budget, silent.
fn regen_caps() -> ModelCaps {
    let mut c = h3();
    c.id = ModelId::new("h3-regen-2k");
    c.served_names = vec!["regen-2k".into()];
    c.tasks = [Task::Regen].into_iter().collect();
    c.audio = None;
    c.frames = FrameGrid::new(0, 124, 124, 124, 124);
    c.canvas.max_area = 2560 * 1440;
    c.canvas.short_edges = vec![1440];
    c.refs = RefLimits {
        images: 0,
        videos: 1,
        audio: 0,
        total: 1,
    };
    c.stream = None;
    c.recipe = Some("h3-regen-2k".into());
    c
}

fn regen_req() -> GenerationRequest {
    let mut r = t2v("regen-2k", "a fox in snow");
    r.task = Task::Regen;
    r.references = vec![Reference {
        kind: MediaKind::Video,
        media: url("https://example.test/draft.mp4"),
    }];
    r
}

#[test]
fn regen_canvas_follows_the_draft_at_1440() {
    let c = regen_caps();
    // Landscape draft (stage_all stages 1280x720): 2560x1440, 124 frames.
    let j = nego(&regen_req(), &c).unwrap();
    assert_eq!(
        (j.width, j.height, j.num_frames, j.fps),
        (2560, 1440, 124, 24)
    );
    assert_eq!(j.task, Task::Regen);
    assert_eq!(j.references.len(), 1);
    // Portrait draft: 1440x2560.
    let r = regen_req();
    let mut st = stage_all(&r);
    st.references[0].1 = staged("video/mp4", Some((768, 1344)), "draft.mp4");
    let j = negotiate(&r, &c, &st).unwrap();
    assert_eq!((j.width, j.height), (1440, 2560));
    // An exact 2K canvas is admitted; past the budget is not.
    let mut r = regen_req();
    r.canvas = CanvasSpec::Exact {
        width: 2560,
        height: 1440,
    };
    assert_eq!(nego(&r, &c).unwrap().width, 2560);
    r.canvas = CanvasSpec::Exact {
        width: 2592,
        height: 1440,
    };
    assert!(nego(&r, &c).is_err());
    // The trained-cap H3 model refuses the task outright.
    assert!(nego(&regen_req(), &h3()).is_err());
}

#[test]
fn regen_shape_is_one_draft_video() {
    let c = regen_caps();
    // No draft, an image draft, and two drafts all refuse.
    let mut r = regen_req();
    r.references.clear();
    assert!(nego(&r, &c).is_err());
    let mut r = regen_req();
    r.references[0].kind = MediaKind::Image;
    assert!(nego(&r, &c).is_err());
    let mut r = regen_req();
    r.references.push(r.references[0].clone());
    assert!(nego(&r, &c).is_err());
    // Empty prompt refuses (the refine is prompt-conditioned).
    let mut r = regen_req();
    r.prompt = "  ".into();
    assert!(nego(&r, &c).is_err());
    // A 5 s draft is not a Ref2VA duration error: frame count is the
    // pipeline's exact check.
    let r = regen_req();
    let mut st = stage_all(&r);
    st.references[0].1.probe.duration_s = Some(121.0 / 24.0);
    assert!(negotiate(&r, &c, &st).is_ok());
}
