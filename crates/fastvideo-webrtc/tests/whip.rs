//! WHIP publisher against an in-process mock WHIP endpoint (axum) whose
//! media side is a second str0m host (WP-04).
#![cfg(all(feature = "whip", feature = "str0m"))]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, post};
use axum::Router;
use fastvideo_webrtc::channel::ChannelPolicy;
use fastvideo_webrtc::host::{AnswerOptions, AudioLayout, HostConfig, Peer, PeerEvent, RtcHost};
use fastvideo_webrtc::profile::EncodeProfile;
use fastvideo_webrtc::sdp::{MediaKind, Sdp};
use fastvideo_webrtc::whip::{
    WhipAuth, WhipClient, WhipConfig, WhipPublishOptions, WhipPublisher, WhipTarget,
};
use fastvideo_webrtc::writer::{video_rtp_time, AudioPacket, TrackKind, VideoCodec, VideoFrame};
use fastvideo_webrtc::WebrtcError;
use url::Url;

#[derive(Default)]
struct Seen {
    posts: Vec<(Option<String>, Option<String>, String)>, // content-type, authorization, body
    deletes: Vec<(String, Option<String>)>,               // id, authorization
}

#[derive(Clone)]
struct Mock {
    host: RtcHost,
    seen: Arc<Mutex<Seen>>,
    peers: Arc<Mutex<Vec<Peer>>>,
    token: &'static str,
    /// Write the answer's candidates the way Cloudflare Stream does.
    cloudflare: bool,
}

fn header(h: &HeaderMap, k: &str) -> Option<String> {
    h.get(k).and_then(|v| v.to_str().ok()).map(str::to_string)
}

async fn whip_post(State(m): State<Mock>, headers: HeaderMap, body: String) -> Response {
    let auth = header(&headers, "authorization");
    m.seen.lock().unwrap().posts.push((
        header(&headers, "content-type"),
        auth.clone(),
        body.clone(),
    ));
    if auth.as_deref() != Some(&format!("Bearer {}", m.token))
        && auth.as_deref() != Some("Basic c3Ryb2JlOnB3")
    {
        return (StatusCode::UNAUTHORIZED, "bad token").into_response();
    }
    if header(&headers, "content-type").as_deref() != Some("application/sdp") {
        return StatusCode::UNSUPPORTED_MEDIA_TYPE.into_response();
    }
    // An SFU receives: answer every offered m-line recvonly (str0m inverts).
    let audio = Sdp::parse(&body).ok().and_then(|s| {
        s.media
            .iter()
            .any(|x| x.kind() == MediaKind::Audio)
            .then_some(AudioLayout::Stereo)
    });
    // A Cloudflare-style endpoint is ICE-lite: it never starts checks, it
    // only answers them, so the publisher must find its candidate in the
    // answer. Hide the offer's candidates from the mock so it cannot
    // start its own checks toward the publisher.
    let offer = if m.cloudflare {
        body.split("\r\n")
            .filter(|l| !l.starts_with("a=candidate:") && !l.starts_with("a=end-of-candidates"))
            .map(|l| format!("{l}\r\n"))
            .collect::<String>()
    } else {
        body.clone()
    };
    match m
        .host
        .answer(
            &offer,
            AnswerOptions {
                audio,
                channels: ChannelPolicy::none(),
                // An SFU that takes any of Cloudflare's WHIP codecs.
                video_codecs: vec![VideoCodec::H264, VideoCodec::Vp8, VideoCodec::Vp9],
                ..Default::default()
            },
        )
        .await
    {
        Ok((peer, answer)) => {
            let answer = if m.cloudflare {
                cloudflare_candidates(&answer)
            } else {
                answer
            };
            let id = peer.id();
            m.peers.lock().unwrap().push(peer);
            // Relative Location, resolved by the client per RFC 3986.
            (
                StatusCode::CREATED,
                [
                    ("content-type", "application/sdp".to_string()),
                    ("location", format!("whip/{id}")),
                ],
                answer,
            )
                .into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    }
}

async fn whip_delete(
    State(m): State<Mock>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> StatusCode {
    m.seen
        .lock()
        .unwrap()
        .deletes
        .push((id, header(&headers, "authorization")));
    StatusCode::OK
}

/// Cloudflare Stream's WHIP answer (2026-12-06) writes each candidate as
/// `... typ host ufrag <64 hex> generation 0`, once for component 1 and
/// once for component 2. str0m's grammar wants `generation` first and
/// silently drops a line in this order.
fn cloudflare_candidates(answer: &str) -> String {
    let uf = "33ad99981dc9138e582df7a4e7075e685c6fd9b0567bdee4dd983fe14ff35e81";
    let mut out = String::new();
    for l in answer.split("\r\n").filter(|l| !l.is_empty()) {
        if l.starts_with("a=candidate:") {
            let base = l.split(" ufrag ").next().unwrap_or(l);
            let c1 = format!("{base} ufrag {uf} generation 0");
            let c2 = c1.replacen(" 1 udp ", " 2 udp ", 1);
            out.push_str(&format!("{c1}\r\n{c2}\r\n"));
        } else {
            out.push_str(&format!("{l}\r\n"));
        }
    }
    out
}

async fn start_mock(token: &'static str) -> (Url, Mock) {
    start_mock_with(token, false).await
}

async fn start_mock_with(token: &'static str, cloudflare: bool) -> (Url, Mock) {
    let host = RtcHost::bind(HostConfig::loopback(true, false))
        .await
        .unwrap();
    let mock = Mock {
        host,
        seen: Default::default(),
        peers: Default::default(),
        token,
        cloudflare,
    };
    let app = Router::new()
        .route("/live/whip", post(whip_post))
        .route("/live/whip/{id}", delete(whip_delete))
        .with_state(mock.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (
        Url::parse(&format!("http://{addr}/live/whip")).unwrap(),
        mock,
    )
}

async fn next_media(peer: &mut Peer, kind: TrackKind) -> (u64, bytes::Bytes) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        match tokio::time::timeout_at(deadline, peer.next_event())
            .await
            .expect("timed out waiting for media")
        {
            Some(PeerEvent::Media {
                kind: k,
                rtp_time,
                data,
                ..
            }) if k == kind => return (rtp_time, data),
            Some(PeerEvent::Closed(r)) => panic!("closed: {r:?}"),
            Some(_) => {}
            None => panic!("events ended"),
        }
    }
}

fn idr(i: u8) -> Vec<u8> {
    let mut v = vec![
        0, 0, 0, 1, 0x67, 0x42, 0xe0, 0x1f, 0, 0, 0, 1, 0x68, 0xce, 0, 0, 0, 1, 0x65, i,
    ];
    v.extend(std::iter::repeat_n(0x5a, 2500));
    v
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn publishes_av_and_deletes_on_teardown() {
    let (url, mock) = start_mock("tok").await;
    let publisher_host = RtcHost::bind(HostConfig::loopback(true, false))
        .await
        .unwrap();
    let mut publisher = WhipPublisher::publish(
        &publisher_host,
        WhipConfig::new(url.clone(), WhipAuth::Bearer("tok".into())),
        WhipPublishOptions {
            audio: Some(AudioLayout::Stereo),
            stun: vec![],
            ..Default::default()
        },
    )
    .await
    .unwrap();

    // What the endpoint saw.
    {
        let seen = mock.seen.lock().unwrap();
        let (ct, auth, offer) = &seen.posts[0];
        assert_eq!(ct.as_deref(), Some("application/sdp"));
        assert_eq!(auth.as_deref(), Some("Bearer tok"));
        let o = Sdp::parse(offer).unwrap();
        assert!(o.has_end_of_candidates(), "complete offer");
        assert!(!o.candidates().is_empty());
        assert!(!offer.contains("a=ice-options:trickle"));
        let video = o
            .media
            .iter()
            .find(|m| m.kind() == MediaKind::Video)
            .unwrap();
        let first = video.codecs().into_iter().next().unwrap();
        assert!(first.is("H264"), "H.264 offered first: {}", video.m_line);
        assert!(
            video.codecs().iter().all(|c| c.is("H264") || c.is("rtx")),
            "no VP8: {}",
            video.m_line
        );
        assert_eq!(
            video.direction(),
            fastvideo_webrtc::sdp::Direction::SendOnly
        );
        assert!(offer.contains("stereo=1"));
        // A MediaMTX-style URL is guessed as a native target: level 4.0.
        assert!(offer.contains("profile-level-id=42e028"), "{offer}");
        assert!(!offer.contains("profile-level-id=42e01f"), "{offer}");
    }
    assert_eq!(publisher.profile(), EncodeProfile::NATIVE);
    assert_eq!(publisher.negotiated_video_codec(), Some("H264"));
    let resource = publisher.resource_url().unwrap().clone();
    assert!(
        resource.as_str().starts_with(url.as_str()),
        "{resource} resolved against {url}"
    );

    let mut server_peer = mock.peers.lock().unwrap().pop().unwrap();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        match tokio::time::timeout_at(deadline, publisher.peer().next_event())
            .await
            .unwrap()
        {
            Some(PeerEvent::Connected) => break,
            Some(PeerEvent::Closed(r)) => panic!("{r:?}"),
            _ => {}
        }
    }
    let handle = publisher.peer().handle().clone();
    let sender = tokio::spawn(async move {
        for i in 0..20u64 {
            handle
                .send_video(VideoFrame::new(idr(i as u8), video_rtp_time(i, 24)))
                .unwrap();
            handle
                .send_audio(AudioPacket::new(vec![0xfc, i as u8], i * 960))
                .unwrap();
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    });
    let (t, data) = next_media(&mut server_peer, TrackKind::Video).await;
    assert_eq!(data[..], idr((t / 3750) as u8)[..]);
    let (t, data) = next_media(&mut server_peer, TrackKind::Audio).await;
    assert_eq!(&data[..], &[0xfc, (t / 960) as u8]);
    sender.await.unwrap();

    // Teardown DELETEs the resolved resource with the same credentials.
    let status = publisher.teardown().await.unwrap();
    assert_eq!(status, Some(200));
    let seen = mock.seen.lock().unwrap();
    assert_eq!(seen.deletes.len(), 1);
    assert_eq!(seen.deletes[0].1.as_deref(), Some("Bearer tok"));
    assert_eq!(
        resource.path_segments().unwrap().next_back().unwrap(),
        seen.deletes[0].0
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn video_only_offer_has_no_audio_mline_and_basic_auth() {
    let (url, mock) = start_mock("unused").await;
    let host = RtcHost::bind(HostConfig::loopback(true, false))
        .await
        .unwrap();
    let publisher = WhipPublisher::publish(
        &host,
        WhipConfig::new(url, WhipAuth::from_user_token("strobe", "pw"))
            .with_target(WhipTarget::Cloudflare),
        WhipPublishOptions {
            audio: None,
            stun: vec![],
            ..Default::default()
        },
    )
    .await
    .unwrap();
    {
        let seen = mock.seen.lock().unwrap();
        let (_, auth, offer) = &seen.posts[0];
        assert_eq!(auth.as_deref(), Some("Basic c3Ryb2JlOnB3"));
        let o = Sdp::parse(offer).unwrap();
        assert_eq!(o.media.len(), 1, "video m-line only: {offer}");
        assert_eq!(o.media[0].kind(), MediaKind::Video);
        // Cloudflare target: level 3.1 offered (resolution stays native).
        assert!(offer.contains("profile-level-id=42e01f"), "{offer}");
        assert!(!offer.contains("profile-level-id=42e028"), "{offer}");
    }
    assert_eq!(publisher.profile(), EncodeProfile::CLOUDFLARE);
    // Dropping without teardown still DELETEs (best effort, spawned).
    drop(publisher);
    for _ in 0..50 {
        if !mock.seen.lock().unwrap().deletes.is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(mock.seen.lock().unwrap().deletes.len(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rejected_post_is_an_error_without_delete() {
    let (url, mock) = start_mock("right").await;
    let host = RtcHost::bind(HostConfig::loopback(true, false))
        .await
        .unwrap();
    let err = WhipPublisher::publish(
        &host,
        WhipConfig::new(url.clone(), WhipAuth::Bearer("wrong".into())),
        WhipPublishOptions {
            stun: vec![],
            ..Default::default()
        },
    )
    .await
    .unwrap_err();
    match err {
        WebrtcError::WhipStatus { status, body } => {
            assert_eq!(status, 401);
            assert_eq!(body, "bad token");
        }
        e => panic!("{e:?}"),
    }
    assert!(mock.seen.lock().unwrap().deletes.is_empty());

    // Raw client: a non-SDP 2xx is refused, and timeouts are reported.
    let client = WhipClient::new(WhipConfig {
        timeout: Duration::from_millis(500),
        ..WhipConfig::new(
            Url::parse("http://127.0.0.1:9/whip").unwrap(),
            WhipAuth::None,
        )
    })
    .unwrap();
    assert!(matches!(
        client.post_offer("v=0\r\n").await,
        Err(WebrtcError::Whip(_))
    ));
}

/// `codec: vp8 | vp9`: only that codec is offered, the answer carries it,
/// and the publisher sends on its payload type.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offers_only_the_chosen_vpx_codec() {
    for (codec, name) in [(VideoCodec::Vp8, "VP8"), (VideoCodec::Vp9, "VP9")] {
        let (url, mock) = start_mock("tok").await;
        let host = RtcHost::bind(HostConfig::loopback(true, false))
            .await
            .unwrap();
        let mut publisher = WhipPublisher::publish(
            &host,
            WhipConfig::new(url, WhipAuth::Bearer("tok".into()))
                .with_target(WhipTarget::Cloudflare)
                .with_codec(codec),
            WhipPublishOptions {
                audio: None,
                stun: vec![],
                ..Default::default()
            },
        )
        .await
        .unwrap();
        {
            let seen = mock.seen.lock().unwrap();
            let o = Sdp::parse(&seen.posts[0].2).unwrap();
            let video = o
                .media
                .iter()
                .find(|m| m.kind() == MediaKind::Video)
                .unwrap();
            let codecs = video.codecs();
            assert!(
                codecs.iter().all(|c| c.is(name) || c.is("rtx")),
                "{name} only: {}",
                video.m_line
            );
            assert!(codecs.iter().any(|c| c.is(name)));
        }
        assert_eq!(publisher.negotiated_video_codec(), Some(name));
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            match tokio::time::timeout_at(deadline, publisher.peer().next_event())
                .await
                .unwrap()
            {
                Some(PeerEvent::Connected) => break,
                Some(PeerEvent::Closed(r)) => panic!("{r:?}"),
                _ => {}
            }
        }
        assert_eq!(publisher.peer().handle().video_codec(), Some(codec));
        if codec == VideoCodec::Vp8 {
            // A VP8 keyframe header (P bit clear) and filler: str0m carries it whole.
            let mut server_peer = mock.peers.lock().unwrap().pop().unwrap();
            let handle = publisher.peer().handle().clone();
            let sender = tokio::spawn(async move {
                for i in 0..20u64 {
                    let mut f = vec![0x10, 0x02, 0x00, 0x9d, 0x01, 0x2a, 0x40, 0x01, 0xb4, 0x00];
                    f.extend(std::iter::repeat_n(i as u8, 1800));
                    handle
                        .send_video(VideoFrame::new(f, video_rtp_time(i, 24)))
                        .unwrap();
                    tokio::time::sleep(Duration::from_millis(15)).await;
                }
            });
            let (_, data) = next_media(&mut server_peer, TrackKind::Video).await;
            assert_eq!(data.len(), 1810, "one whole VP8 frame");
            sender.await.unwrap();
        }
        let _ = publisher.teardown().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn connects_when_the_answer_writes_candidates_like_cloudflare() {
    let (url, _mock) = start_mock_with("tok", true).await;
    let publisher_host = RtcHost::bind(HostConfig::loopback(true, false))
        .await
        .unwrap();
    let mut publisher = WhipPublisher::publish(
        &publisher_host,
        WhipConfig::new(url, WhipAuth::Bearer("tok".into())),
        WhipPublishOptions {
            audio: None,
            stun: vec![],
            ..Default::default()
        },
    )
    .await
    .unwrap();
    // Before the fix the answer's candidates were dropped by str0m, the
    // agent had nothing to check, and this never left ICE `Checking`.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        match tokio::time::timeout_at(deadline, publisher.peer().next_event())
            .await
            .expect("ICE/DTLS did not connect to an answer written like Cloudflare's")
        {
            Some(PeerEvent::Connected) => break,
            Some(PeerEvent::Closed(r)) => panic!("closed: {r:?}"),
            Some(_) => {}
            None => panic!("events ended"),
        }
    }
    publisher.teardown().await.unwrap();
    publisher_host.shutdown().await;
}
