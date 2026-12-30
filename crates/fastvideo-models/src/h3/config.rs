//! Configuration of the four FastH3 components, mirroring the `config.json`
//! files of `FastVideo/FastVideo-FastH3-8-Step-V2`, plus the request geometry
//! that follows from them (canvas, frame alignment, latent and audio counts).
//!
//! `fastvideo-models` does not depend on serde, so these are hand-written
//! constructors holding the exact checkpoint values rather than deserializers.
//! The values were read from the Hub on 2026-09-19; docs/ports/h3.md lists the
//! source file for each.
//!
//! Python references (FastVideo is what the checkpoint was trained with):
//! `fastvideo/pipelines/basic/minimax_h3/packing.py` for the geometry helpers,
//! diffusers `autoencoder_kl_minimax_h3.py` for the VAE chunk arithmetic.

/// Row modality tags of the packed sequence (`packing.py:17-19`). They index
/// the AdaLN table as `timestep_index * 3 + tag`.
pub const TAG_VIDEO: u8 = 0;
pub const TAG_TEXT: u8 = 1;
pub const TAG_AUDIO: u8 = 2;
/// `MINIMAX_H3_MODALITY_NUM`.
pub const MODALITY_NUM: usize = 3;

/// `transformer/config.json` (`MiniMaxH3Transformer3DModel`).
#[derive(Debug, Clone, PartialEq)]
pub struct H3TransformerConfig {
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    /// Residual width. Smaller than `heads * head_dim` (5376 < 7168).
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_refiner_layers: usize,
    /// SwiGLU inner width; `fc_in` is `hidden -> 2 * ffn_dim`, value half first.
    pub ffn_dim: usize,
    pub in_channels: usize,
    pub audio_in_channels: usize,
    pub patch_size: [usize; 3],
    pub text_dim: usize,
    pub freq_dim: usize,
    pub time_embed_hidden_dim: usize,
    pub time_embed_dim: usize,
    /// Rotary frequencies per axis; `2 * 3 * rope_freq_dim` channels rotate.
    pub rope_freq_dim: usize,
    pub rope_theta: f64,
    pub norm_eps: f64,
    pub qk_norm_eps: f64,
    pub final_norm_eps: f64,
    /// Rank of the factorized AdaLN (FastH3 Trim: 16). `None`: every block
    /// owns a full `Linear(time_embed_dim, 96768)` on `silu(temb)`. `Some(r)`:
    /// one shared `adaln_basis: Linear(time_embed_dim, r, bias=False)` on
    /// `silu(temb)`, and each block's `adaln_proj.linear` (and `norm_out.linear`)
    /// is `Linear(r, ...)` on the basis output with no further `silu`. Upstream
    /// keeps these three in float16 (FastVideo `minimax_h3.py`
    /// `_get_parameter_dtype`, `forward`: `adaln_basis(silu(temb).to(fp16))`).
    pub adaln_rank: Option<usize>,
    /// Blocks of the network the checkpoint was pruned from (50 for H3).
    /// Metadata only: the stored blocks are renumbered `0..num_layers`.
    pub source_num_layers: usize,
    /// Which source blocks survived, in order (`kept_block_indices` of
    /// `transformer/config.json`). Metadata only: no upstream code reads it
    /// (FastVideo `configs/models/dits/minimax_h3.py` has no such field; RoPE,
    /// VSA and the AdaLN table are block-index independent), so it is checked
    /// for consistency and logged, never used to index anything.
    pub kept_block_indices: Vec<usize>,
    /// PDD output heads (`pdd_steps` of FastH3 Omni's
    /// `transformer_ref/config.json`, 32): `proj_out` / `audio_proj_out` are
    /// `pdd_steps` times as wide, grid-major (rows `j*out..(j+1)*out` are
    /// head `j`). `None`: one head.
    pub pdd_steps: Option<usize>,
}

/// The source blocks `FastVideo/FastVideo-FastH3-Trim-8-Step` keeps
/// (`transformer/config.json` at 9edcb65): 42 of 50, dropping 6, 7, 9, 13, 15,
/// 16, 22 and 23.
pub const FASTH3_TRIM_KEPT_BLOCKS: [usize; 42] = [
    0, 1, 2, 3, 4, 5, 8, 10, 11, 12, 14, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
];

impl H3TransformerConfig {
    /// `FastVideo/FastVideo-FastH3-Trim-8-Step` `transformer/config.json`: the
    /// H3 dims with 42 blocks and a rank-16 shared AdaLN basis.
    pub fn fasth3_trim_8step() -> Self {
        Self {
            num_layers: FASTH3_TRIM_KEPT_BLOCKS.len(),
            adaln_rank: Some(16),
            source_num_layers: 50,
            kept_block_indices: FASTH3_TRIM_KEPT_BLOCKS.to_vec(),
            ..Self::fasth3_8step()
        }
    }

    /// Apply a pruned / rank-reduced `transformer/config.json`'s three extra
    /// fields to these (otherwise identical) dims, checking them against each
    /// other: `num_layers` blocks, strictly increasing kept indices below
    /// `source_num_layers`, and `0 < adaln_rank <= time_embed_dim` (the
    /// upstream check). A config without `kept_block_indices` keeps every
    /// block (`0..num_layers`).
    pub fn with_pruning(
        mut self,
        num_layers: usize,
        source_num_layers: Option<usize>,
        kept_block_indices: Option<Vec<usize>>,
        adaln_rank: Option<usize>,
    ) -> Result<Self, String> {
        if num_layers == 0 {
            return Err("h3 transformer config: num_layers 0".into());
        }
        let source = source_num_layers.unwrap_or(num_layers);
        let kept = kept_block_indices.unwrap_or_else(|| (0..num_layers).collect());
        if kept.len() != num_layers {
            return Err(format!(
                "h3 transformer config: {} kept_block_indices for num_layers {num_layers}",
                kept.len()
            ));
        }
        if kept.windows(2).any(|w| w[0] >= w[1]) || kept.last().is_some_and(|&l| l >= source) {
            return Err(format!(
                "h3 transformer config: kept_block_indices must increase strictly below source_num_layers {source}: {kept:?}"
            ));
        }
        if let Some(r) = adaln_rank {
            if r == 0 || r > self.time_embed_dim {
                return Err(format!(
                    "h3 transformer config: adaln_rank {r} outside (0, time_embed_dim={}]",
                    self.time_embed_dim
                ));
            }
        }
        self.num_layers = num_layers;
        self.source_num_layers = source;
        self.kept_block_indices = kept;
        self.adaln_rank = adaln_rank;
        Ok(self)
    }

    /// Input width of every block's `adaln_proj.linear` and of
    /// `norm_out.linear`: the rank when factorized, else `time_embed_dim`.
    pub fn adaln_in_dim(&self) -> usize {
        self.adaln_rank.unwrap_or(self.time_embed_dim)
    }

    /// Whether this is a pruned checkpoint (fewer blocks than its source).
    pub fn is_pruned(&self) -> bool {
        self.num_layers < self.source_num_layers
    }

    pub fn fasth3_8step() -> Self {
        Self {
            num_attention_heads: 56,
            attention_head_dim: 128,
            hidden_size: 5376,
            num_layers: 50,
            num_refiner_layers: 2,
            ffn_dim: 14336,
            in_channels: 24,
            audio_in_channels: 32,
            patch_size: [1, 2, 2],
            text_dim: 5120,
            freq_dim: 256,
            time_embed_hidden_dim: 5376,
            time_embed_dim: 2688,
            rope_freq_dim: 16,
            rope_theta: 10000.0,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
            final_norm_eps: 1e-5,
            adaln_rank: None,
            source_num_layers: 50,
            kept_block_indices: (0..50).collect(),
            pdd_steps: None,
        }
    }

    /// `heads * head_dim`, the width of Q/K/V and `to_gate_compress`.
    pub fn inner_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    /// Input width of `proj_in`: `in_channels * prod(patch_size)`.
    pub fn video_patch_dim(&self) -> usize {
        self.in_channels * self.patch_size.iter().product::<usize>()
    }

    /// Leading channels of every head that RoPE rotates (96 of 128).
    pub fn rotary_dim(&self) -> usize {
        2 * 3 * self.rope_freq_dim
    }

    /// Output width of one block's `adaln_proj.linear`: 6 parameters for each
    /// of the 3 modalities.
    pub fn adaln_out_dim(&self) -> usize {
        6 * self.hidden_size * MODALITY_NUM
    }

    /// `inv_freq[k] = theta^(-k / rope_freq_dim)`, shared by the three axes
    /// (`minimax_h3.py:79`: `theta ** (arange(0, 2F, 2) / (2F))`), in float32
    /// as the reference buffer is.
    pub fn rope_inv_freq(&self) -> Vec<f32> {
        let f = self.rope_freq_dim;
        (0..f)
            .map(|k| {
                let exponent = (2 * k) as f32 / (2 * f) as f32;
                1.0f32 / (self.rope_theta as f32).powf(exponent)
            })
            .collect()
    }
}

/// `vae/config.json` (`AutoencoderKLMiniMaxH3`, "f16t4d24").
#[derive(Debug, Clone, PartialEq)]
pub struct H3VideoVaeConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    /// Encoder only; T2AV never runs the encoder.
    pub block_out_channels: [usize; 6],
    pub layers_per_block: usize,
    pub spatial_downsample_factors: [usize; 6],
    pub temporal_downsample_factors: [usize; 6],
    pub norm_num_groups: usize,
    pub norm_eps: f64,
    pub decoder_num_layers: usize,
    pub decoder_num_attention_heads: usize,
    pub decoder_attention_head_dim: usize,
    pub decoder_num_register_tokens: usize,
    pub decoder_ffn_mult: usize,
    pub decoder_rope_theta: f64,
    pub decoder_rope_dim_ratio: f64,
    pub decoder_norm_eps: f64,
    /// Pixel frames per encoder chunk.
    pub clip_length: usize,
    /// Trailing latent frames dropped per encode.
    pub token_drop: usize,
    pub latents_mean: [f64; 24],
    pub latents_std: [f64; 24],
    /// Spatial tiling is on by default in both upstreams and changes the
    /// output (`autoencoder_kl_minimax_h3.py:608-615`). Pixels.
    pub tile_sample_min_size: usize,
    pub tile_sample_min_overlap: usize,
}

/// ImageNet statistics the VAE's pixel space is normalized with
/// (`minimax_h3_video.py:603-612`): `rgb01 = sample * std + mean`, clamped.
pub const H3_PIXEL_MEAN: [f64; 3] = [0.485, 0.456, 0.406];
pub const H3_PIXEL_STD: [f64; 3] = [0.229, 0.224, 0.225];

impl H3VideoVaeConfig {
    pub fn fasth3_8step() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 24,
            block_out_channels: [128, 256, 256, 512, 512, 1024],
            layers_per_block: 2,
            spatial_downsample_factors: [2, 2, 2, 2, 1, 1],
            temporal_downsample_factors: [1, 2, 2, 1, 1, 1],
            norm_num_groups: 32,
            norm_eps: 1e-6,
            decoder_num_layers: 36,
            decoder_num_attention_heads: 32,
            decoder_attention_head_dim: 64,
            decoder_num_register_tokens: 4,
            decoder_ffn_mult: 4,
            decoder_rope_theta: 100.0,
            decoder_rope_dim_ratio: 0.75,
            decoder_norm_eps: 1e-5,
            clip_length: 17,
            token_drop: 3,
            #[rustfmt::skip]
            latents_mean: [
                0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
                -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
                -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
                -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
                -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
                -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
            ],
            #[rustfmt::skip]
            latents_std: [
                1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
                1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
                0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
                0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
                2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
                3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
            ],
            tile_sample_min_size: 256,
            tile_sample_min_overlap: 64,
        }
    }

    /// `FastVideo/FastVideo-FastH3-Trim-8-Step` `vae/config.json`: the
    /// "LynnReal lightweight" video VAE. The same `AutoencoderKLMiniMaxH3`, the
    /// same latent space (`latents_mean` / `latents_std` equal) and decoder
    /// width; the ViT decoder has 26 blocks instead of 36 and is stored in
    /// float16 (`vae/diffusion_pytorch_model.safetensors`, 4.23 GB).
    pub fn fasth3_trim_8step() -> Self {
        Self {
            decoder_num_layers: 26,
            ..Self::fasth3_8step()
        }
    }

    /// 16: also the ViT decoder's spatial patch size.
    pub fn spatial_compression_ratio(&self) -> usize {
        self.spatial_downsample_factors.iter().product()
    }

    /// 4: also the ViT decoder's temporal patch size.
    pub fn temporal_compression_ratio(&self) -> usize {
        self.temporal_downsample_factors.iter().product()
    }

    /// ViT decoder width, `heads * head_dim` = 2048.
    pub fn decoder_dim(&self) -> usize {
        self.decoder_num_attention_heads * self.decoder_attention_head_dim
    }

    /// Rotated channels per decoder head: `int(head_dim * ratio)` = 48.
    pub fn decoder_rotary_dim(&self) -> usize {
        (self.decoder_attention_head_dim as f64 * self.decoder_rope_dim_ratio) as usize
    }

    /// Output width of the decoder's `proj_out`: `3 * 4 * 16 * 16` = 3072.
    pub fn decoder_patch_dim(&self) -> usize {
        let s = self.spatial_compression_ratio();
        self.out_channels * self.temporal_compression_ratio() * s * s
    }

    /// `frame_pre_padding = (-clip_length) % t_ratio` = 3
    /// (`autoencoder_kl_minimax_h3.py:596`).
    pub fn frame_pre_padding(&self) -> usize {
        let r = self.temporal_compression_ratio();
        (r - self.clip_length % r) % r
    }

    /// `tokens_chunk_size = ceil(clip_length / t_ratio)` = 5.
    pub fn tokens_chunk_size(&self) -> usize {
        self.clip_length.div_ceil(self.temporal_compression_ratio())
    }

    /// `token_overlap = (-token_drop) % tokens_chunk_size` = 2, so one decoder
    /// call sees `tokens_chunk_size + token_overlap` = 7 latent frames.
    pub fn token_overlap(&self) -> usize {
        let c = self.tokens_chunk_size();
        (c - self.token_drop % c) % c
    }

    /// `frame_overlap = max(token_overlap * t_ratio - frame_pre_padding, 0)` = 5
    /// pixel frames cross-faded between consecutive chunks.
    pub fn frame_overlap(&self) -> usize {
        (self.token_overlap() * self.temporal_compression_ratio())
            .saturating_sub(self.frame_pre_padding())
    }

    /// `(pad_tokens, num_chunks, decoded_frames)` for a latent clip, as
    /// FastVideo `_temporal_decode_plan` (`minimax_h3_video.py:890-917`).
    /// For the `5n + 2` latents a request produces this is `(0, n, 17n + 5)`.
    pub fn temporal_decode_plan(&self, latent_frames: usize) -> (usize, usize, usize) {
        let chunk = self.tokens_chunk_size();
        let ratio = self.temporal_compression_ratio();
        let has_drop = usize::from(self.token_drop > 0);
        let num_tokens = latent_frames + self.token_drop;
        let mut pad_tokens = (chunk - num_tokens % chunk) % chunk;
        let mut num_chunks = ((num_tokens + pad_tokens) / chunk).saturating_sub(has_drop);
        if num_chunks < 1 {
            pad_tokens += chunk;
            num_chunks = 1;
        }
        let mut frames = num_chunks * (chunk * ratio - self.frame_pre_padding());
        if self.token_drop > 0 {
            frames += self.frame_overlap();
        }
        let intra_tail = self.clip_length % ratio;
        let pad_frames: usize = (0..pad_tokens)
            .map(|offset| {
                // The last latent of a chunk covers `clip_length % ratio` frames, the rest `ratio`.
                let position_in_chunk = (latent_frames + offset) % chunk;
                if intra_tail != 0 && position_in_chunk == 0 {
                    intra_tail
                } else {
                    ratio
                }
            })
            .sum();
        (pad_tokens, num_chunks, frames.saturating_sub(pad_frames))
    }

    /// `_split_tiles` (`autoencoder_kl_minimax_h3.py:645-666`): tile starts and
    /// the overlap between each consecutive pair, in pixels. Every tile is
    /// `tile_sample_min_size` wide unless the axis fits in one tile.
    pub fn split_tiles(&self, length: usize) -> (Vec<usize>, Vec<usize>) {
        let tile = self.tile_sample_min_size;
        let min_overlap = self.tile_sample_min_overlap;
        if tile >= length {
            return (vec![0], Vec::new());
        }
        let mut num_tiles = length.div_ceil(tile);
        while tile * num_tiles < min_overlap * (num_tiles - 1) + length {
            num_tiles += 1;
        }
        let mut overlaps = vec![min_overlap; num_tiles - 1];
        let remaining = tile * num_tiles - min_overlap * (num_tiles - 1) - length;
        let step = self.spatial_compression_ratio();
        for i in 0..remaining / step {
            overlaps[i % (num_tiles - 1)] += step;
        }
        let mut starts = vec![0usize];
        for overlap in &overlaps {
            starts.push(starts[starts.len() - 1] + tile - overlap);
        }
        (starts, overlaps)
    }
}

/// `audio_vae/config.json` (`AutoencoderKLMiniMaxH3Audio`): DAC encoder,
/// BigVGAN decoder, mono; stereo is two batch items through the same weights.
#[derive(Debug, Clone, PartialEq)]
pub struct H3AudioVaeConfig {
    pub encoder_dim: usize,
    pub encoder_rates: [usize; 5],
    pub latent_dim: usize,
    pub latent_channels: usize,
    pub num_attention_heads: usize,
    pub decoder_dim: usize,
    pub decoder_rates: [usize; 7],
    pub decoder_kernel_sizes: [usize; 7],
    pub resblock_kernel_sizes: [usize; 3],
    pub resblock_dilation_sizes: [[usize; 3]; 3],
    pub sampling_rate: usize,
    pub latents_mean: [f64; 32],
    pub latents_std: [f64; 32],
}

impl H3AudioVaeConfig {
    pub fn fasth3_8step() -> Self {
        Self {
            encoder_dim: 64,
            encoder_rates: [2, 4, 4, 5, 5],
            latent_dim: 2048,
            latent_channels: 32,
            num_attention_heads: 8,
            decoder_dim: 1024,
            decoder_rates: [5, 5, 2, 2, 2, 2, 2],
            decoder_kernel_sizes: [9, 9, 4, 4, 4, 4, 4],
            resblock_kernel_sizes: [3, 7, 11],
            resblock_dilation_sizes: [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            sampling_rate: 32000,
            #[rustfmt::skip]
            latents_mean: [
                -0.020211687488382354, 0.3876466479950502, -0.04398279799186767, -0.28591514936373,
                0.08179686214561671, -0.35782641352446604, 0.040623809960919084, -0.01552534501956604,
                -0.223362481667332, 0.1821006842509091, 0.2941778783780663, -0.07901167601970885,
                -0.056815072777201, -0.3699028221860095, -0.31616315591624855, 0.5905951377425391,
                -0.052139568068853864, 0.013673160263486295, -0.03691647864630577, 0.09732660653298163,
                -0.3394662328788498, -0.30685677538541667, -0.24504598907458763, -0.034698524462007344,
                0.02868032184767538, -0.21217779266454084, -0.1678263169941987, 0.3221287889040614,
                -0.1223055851554907, 0.4356604928128464, -0.0502599202236253, 0.3979258376211797,
            ],
            #[rustfmt::skip]
            latents_std: [
                1.6895524230479284, 2.76263727217653, 1.7945344281264435, 1.6801681847309828,
                1.6390226546605453, 2.7788298348882177, 1.7659090095747236, 1.6199757612137327,
                2.6336525640336896, 1.8539356672817833, 2.5056497896915633, 1.811019237886178,
                1.9579657790720237, 1.6685498243529284, 1.4922469314453364, 3.298670198067373,
                1.9491804496832168, 1.8720003270431442, 1.8334080103291832, 1.6488070416529093,
                1.6176957696319716, 1.9131449234774398, 1.5695245398428617, 1.6943659940415912,
                1.8318420762504692, 1.5540637421583379, 1.9344930328968526, 1.599198216109855,
                1.718045989838149, 1.6307219190837705, 1.8661226051202384, 1.5613768203168363,
            ],
        }
    }

    /// Samples per latent frame: `prod(decoder_rates)` = 800, i.e. 40 Hz latents
    /// at 32 kHz. Decoding `n` latents yields exactly `800 n` samples.
    pub fn hop_length(&self) -> usize {
        self.decoder_rates.iter().product()
    }

    /// Latent frames per second per channel (40).
    pub fn latents_per_second(&self) -> usize {
        self.sampling_rate / self.hop_length()
    }

    /// `(in, out)` channels of upsampler `i`: `decoder_dim >> i` to
    /// `decoder_dim >> (i + 1)`.
    pub fn upsampler_channels(&self, i: usize) -> (usize, usize) {
        (self.decoder_dim >> i, self.decoder_dim >> (i + 1))
    }

    /// `ConvTranspose1d` padding of upsampler `i`: `(kernel - rate) / 2`.
    pub fn upsampler_padding(&self, i: usize) -> usize {
        (self.decoder_kernel_sizes[i] - self.decoder_rates[i]) / 2
    }

    /// Output length of upsampler `i`, `(L - 1) * stride - 2 * pad + kernel`.
    /// Equals `L * rate` for every stage of this checkpoint.
    pub fn upsampler_out_len(&self, i: usize, len: usize) -> usize {
        (len - 1) * self.decoder_rates[i] + self.decoder_kernel_sizes[i]
            - 2 * self.upsampler_padding(i)
    }
}

/// `text_encoder/config.json` `text_config` (Qwen3-VL-32B language model), plus
/// the H3 conditioning contract on top of it.
#[derive(Debug, Clone, PartialEq)]
pub struct H3TextEncoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    /// Interleaved mRoPE sections `(t, h, w)`; sums to `head_dim / 2`.
    pub mrope_section: [usize; 3],
    pub mrope_interleaved: bool,
    pub attention_bias: bool,
    pub max_position_embeddings: usize,
    /// H3 conditions on HF `hidden_states[50]`: index 0 is the embedding, so
    /// this is the residual stream after decoder layer **49**, with no final
    /// norm (`minimax_h3_qwen3_vl.py:335`, diffusers `encoders.py:99`).
    pub output_hidden_state_index: usize,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    pub image_token_id: u32,
    pub video_token_id: u32,
}

impl H3TextEncoderConfig {
    pub fn fasth3_8step() -> Self {
        Self {
            vocab_size: 151_936,
            hidden_size: 5120,
            intermediate_size: 25600,
            num_hidden_layers: 64,
            num_attention_heads: 64,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            mrope_section: [24, 20, 20],
            mrope_interleaved: true,
            attention_bias: false,
            max_position_embeddings: 262_144,
            output_hidden_state_index: 50,
            vision_start_token_id: 151_652,
            vision_end_token_id: 151_653,
            image_token_id: 151_655,
            video_token_id: 151_656,
        }
    }

    /// Decoder layers that must run (and whose weights must be read): layers
    /// `0..layers_to_run()`, i.e. 0 through 49. Layers 50..63, the final norm,
    /// `lm_head` and the vision tower are never touched by a text-only prompt.
    pub fn layers_to_run(&self) -> usize {
        self.output_hidden_state_index
    }

    /// Query heads sharing one KV head (8).
    pub fn gqa_groups(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }

    /// `inv_freq[i] = theta^(-2i / head_dim)`, `i < head_dim / 2`. For a
    /// text-only prompt all three mRoPE axes carry the same position, so the
    /// interleave is the identity and this is plain 1-D rotate-half RoPE.
    pub fn rope_inv_freq(&self) -> Vec<f32> {
        (0..self.head_dim / 2)
            .map(|i| {
                let exponent = (2 * i) as f32 / self.head_dim as f32;
                1.0f32 / (self.rope_theta as f32).powf(exponent)
            })
            .collect()
    }
}

/// Qwen3-VL vision tower sizes used by MiniMax-H3 (FastVideo
/// `minimax_h3_qwen3_vl` arch config).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H3VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub out_hidden_size: usize,
    pub num_position_embeddings: usize,
    pub deepstack_visual_indexes: [usize; 3],
    /// Image pixel bounds of `smart_resize`: the checkpoint's
    /// `processor/preprocessor_config.json` `size` (`shortest_edge` 65 536,
    /// `longest_edge` 16 777 216 pixels), not Qwen2-VL's defaults. A
    /// 2048-short-edge Ref2VA reference (3552x2048) keeps its 7 104 tokens,
    /// as FastVideo's `processor.image_processor` gives it.
    pub min_pixels: usize,
    pub max_pixels: usize,
    /// Qwen presentation sample rate for reference videos.
    pub video_sample_fps_num: usize,
    pub video_sample_fps_den: usize,
}

impl H3VisionConfig {
    pub fn fasth3_8step() -> Self {
        Self {
            depth: 27,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_heads: 16,
            in_channels: 3,
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            out_hidden_size: 5120,
            num_position_embeddings: 2304,
            deepstack_visual_indexes: [8, 16, 24],
            min_pixels: 65_536,
            max_pixels: 16_777_216,
            video_sample_fps_num: 2,
            video_sample_fps_den: 1,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    pub fn num_grid_per_side(&self) -> usize {
        (self.num_position_embeddings as f64).sqrt() as usize
    }

    pub fn video_sample_fps(&self) -> f64 {
        self.video_sample_fps_num as f64 / self.video_sample_fps_den as f64
    }
}

/// How the sigma grid is built. FastH3 checkpoints name DMD rungs. Sol-H3
/// calls diffusers `set_timesteps(5)` after `set_shift`, which is the uniform
/// linspace, not those rungs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H3SigmaSource {
    /// `dmd_denoising_steps / 1000`, then the modality shift.
    Dmd,
    /// `linspace(1, 0, num_inference_steps)` then the modality shift.
    Uniform,
    /// FastH3 Omni's Parallel Decoding Distillation grid (FastVideo
    /// `fastvideo/layers/pdd.py`): the node sigmas of a shifted
    /// `linspace(0.999, 0, pdd_steps + 1)` fine grid at
    /// [`H3PddContract::step_indices`] (see [`super::schedule::H3PddPlan`]).
    Pdd,
    /// Explicit sigma points ([`H3InferenceContract::explicit_sigmas`]),
    /// handed to the scheduler as-is: Open-H3-Regenerate-2K's released
    /// three-step refine grid ([`super::regen::REGEN_SIGMAS_3`]). The audio
    /// rows are clean conditioning (timestep 1, never stepped), not a
    /// second ladder.
    Explicit,
}

/// The PDD fields of a `fastvideo_inference.json` (FastH3 Omni:
/// `pdd_steps` 32, `pdd_step_indices` `[0, 4, …, 32]`, `grid_max_t` 0.999).
/// The transformer then carries `pdd_steps` output heads per modality, and
/// each forward uses the heads of its block of fine intervals, fused by
/// their integration weights.
#[derive(Debug, Clone, PartialEq)]
pub struct H3PddContract {
    /// Fine-grid indices of the nodes, `0` first and `pdd_steps` last.
    pub step_indices: Vec<usize>,
    pub pdd_steps: usize,
    /// Upper end of the fine grid (`grid_max_t`, 0.999).
    pub grid_max_t: f64,
}

impl H3PddContract {
    pub fn validate(&self, forwards: usize) -> Result<(), String> {
        let i = &self.step_indices;
        if self.pdd_steps == 0 || i.len() < 2 {
            return Err("h3 pdd: pdd_steps 0 or fewer than 2 step indices".into());
        }
        if i[0] != 0 || *i.last().unwrap() != self.pdd_steps || i.windows(2).any(|w| w[0] >= w[1]) {
            return Err(format!(
                "h3 pdd: step indices must rise strictly from 0 to pdd_steps {}: {i:?}",
                self.pdd_steps
            ));
        }
        if i.len() - 1 != forwards {
            return Err(format!(
                "h3 pdd: {} blocks for {forwards} transformer forwards",
                i.len() - 1
            ));
        }
        if !(self.grid_max_t > 0.0 && self.grid_max_t <= 1.0) {
            return Err(format!(
                "h3 pdd: grid_max_t {} outside (0, 1]",
                self.grid_max_t
            ));
        }
        Ok(())
    }
}

/// `fastvideo_inference.json` plus the two `scheduler_config.json` shifts: the
/// recipe this distilled checkpoint was trained for.
#[derive(Debug, Clone, PartialEq)]
pub struct H3InferenceContract {
    /// DMD rungs; `rung / 1000` is the *unshifted* sigma of each forward.
    /// Empty when [`Self::sigma_source`] is [`H3SigmaSource::Uniform`].
    pub dmd_denoising_steps: Vec<u32>,
    /// Sigma-grid points, terminal zero included (`transformer_forwards + 1`).
    pub num_inference_steps: usize,
    pub transformer_forwards: usize,
    pub video_scheduler_shift: f64,
    pub audio_scheduler_shift: f64,
    pub guidance_scale: f64,
    pub vsa_sparsity: f64,
    /// Tokens per VSA tile; 64 is the `(4, 4, 4)` tile.
    pub vsa_tile_size: usize,
    /// Dense attention without `to_gate_compress` / VSA (Preview Dense, Sol-H3 1-GPU).
    pub dense: bool,
    pub sigma_source: H3SigmaSource,
    /// Sigma points for [`H3SigmaSource::Explicit`] (`forwards + 1` values,
    /// strictly decreasing to 0); empty for every other source.
    pub explicit_sigmas: Vec<f64>,
    /// The LongLive-Plug H3 few-step student's transition
    /// (`fresh_noise_scheduler_4step.py`): predict `x0 = x + sigma v`, then
    /// draw fresh noise for the next point, `x' = t' x0 + (1 - t') n`, video
    /// then audio per step, none on the terminal step. `false`: the
    /// deterministic `MiniMaxH3Scheduler.step` every other recipe runs.
    pub fresh_noise: bool,
    /// Parallel Decoding Distillation (FastH3 Omni); with it
    /// [`Self::sigma_source`] is [`H3SigmaSource::Pdd`].
    pub pdd: Option<H3PddContract>,
    /// VSA keep rate of reference-video regions (`vsa_ref_keep_rate`, Omni
    /// 0.1, policy `p2_multi_region`): each reference video is a region of
    /// its own with `ceil(rate * tiles)` key tiles per query tile. `None`:
    /// the single-region plan.
    pub vsa_ref_keep_rate: Option<f64>,
}

impl H3InferenceContract {
    /// `FastVideo/FastVideo-FastH3-Omni-8-Step-V1` `fastvideo_inference.json`:
    /// Ref2VA, 8 forwards on the PDD grid (`pdd_steps` 32, every 4th fine
    /// point), video shift 12, audio shift 3, guidance 1, VSA-H3 0.9 at tile
    /// 128 with reference videos as their own regions at keep 0.1.
    pub fn fasth3_omni() -> Self {
        Self {
            dmd_denoising_steps: Vec::new(),
            num_inference_steps: 9,
            transformer_forwards: 8,
            video_scheduler_shift: 12.0,
            audio_scheduler_shift: 3.0,
            guidance_scale: 1.0,
            vsa_sparsity: 0.9,
            vsa_tile_size: 128,
            dense: false,
            sigma_source: H3SigmaSource::Pdd,
            explicit_sigmas: Vec::new(),
            fresh_noise: false,
            pdd: Some(H3PddContract {
                step_indices: (0..=32).step_by(4).collect(),
                pdd_steps: 32,
                grid_max_t: 0.999,
            }),
            vsa_ref_keep_rate: Some(0.1),
        }
    }

    pub fn fasth3_8step() -> Self {
        Self {
            dmd_denoising_steps: vec![999, 874, 749, 624, 500, 375, 250, 125],
            num_inference_steps: 9,
            transformer_forwards: 8,
            video_scheduler_shift: 10.0,
            audio_scheduler_shift: 3.0,
            guidance_scale: 1.0,
            vsa_sparsity: 0.8,
            vsa_tile_size: 64,
            dense: false,
            sigma_source: H3SigmaSource::Dmd,
            explicit_sigmas: Vec::new(),
            fresh_noise: false,
            pdd: None,
            vsa_ref_keep_rate: None,
        }
    }

    /// FastH3 Preview VSA full checkpoint (`fastvideo_inference.json`):
    /// 4 forwards on the DMD ladder, video shift 12, 90% sparsity, tile 64.
    /// The `4step-vsa` recipe is [`Self::fasth3_preview_lora_vsa`].
    pub fn fasth3_4step_vsa() -> Self {
        Self {
            dmd_denoising_steps: vec![999, 749, 500, 250],
            num_inference_steps: 5,
            transformer_forwards: 4,
            video_scheduler_shift: 12.0,
            audio_scheduler_shift: 3.0,
            guidance_scale: 1.0,
            vsa_sparsity: 0.9,
            vsa_tile_size: 64,
            dense: false,
            sigma_source: H3SigmaSource::Dmd,
            explicit_sigmas: Vec::new(),
            fresh_noise: false,
            pdd: None,
            vsa_ref_keep_rate: None,
        }
    }

    /// FastH3 Preview Dense full checkpoint: same 4-rung ladder, no VSA / gate.
    /// The `4step-dense` recipe is [`Self::fasth3_preview_lora_dense`].
    pub fn fasth3_4step_dense() -> Self {
        Self {
            dmd_denoising_steps: vec![999, 749, 500, 250],
            num_inference_steps: 5,
            transformer_forwards: 4,
            video_scheduler_shift: 12.0,
            audio_scheduler_shift: 3.0,
            guidance_scale: 1.0,
            vsa_sparsity: 0.0,
            vsa_tile_size: 64,
            dense: true,
            sigma_source: H3SigmaSource::Dmd,
            explicit_sigmas: Vec::new(),
            fresh_noise: false,
            pdd: None,
            vsa_ref_keep_rate: None,
        }
    }

    /// `4step-vsa`: base MiniMax-H3 + the Preview v1 `vsa-datafree` LoRA
    /// ([`super::lora::FastH3PreviewVariant`]), as FastVideo's
    /// `run_fasth3_lora_preview_vsa_datafree.sh` runs it: VSA-H3 0.9 / tile 64,
    /// `--steps 5`. The base snapshot has no `fastvideo_inference.json`, so
    /// FastVideo sets no DMD rungs and the schedulers take the uniform 5-point
    /// grid with the base shifts 12 / 3 (sigmas 1, .75, .5, .25 before the
    /// shift, where the full checkpoint's ladder is .999, .749, .5, .25).
    pub fn fasth3_preview_lora_vsa() -> Self {
        Self {
            dmd_denoising_steps: Vec::new(),
            sigma_source: H3SigmaSource::Uniform,
            explicit_sigmas: Vec::new(),
            fresh_noise: false,
            pdd: None,
            vsa_ref_keep_rate: None,
            ..Self::fasth3_4step_vsa()
        }
    }

    /// `4step-dense`: base MiniMax-H3 + the Preview v1 `dense-datafree` LoRA
    /// (`run_fasth3_lora_preview_dense_datafree.sh`, `--no-vsa`), same grid.
    pub fn fasth3_preview_lora_dense() -> Self {
        Self {
            dmd_denoising_steps: Vec::new(),
            sigma_source: H3SigmaSource::Uniform,
            explicit_sigmas: Vec::new(),
            fresh_noise: false,
            pdd: None,
            vsa_ref_keep_rate: None,
            ..Self::fasth3_4step_dense()
        }
    }

    /// Distilled Sol-H3 4-step adapter ([NVlabs Sol-H3](https://github.com/NVlabs/Sana/tree/sol-engine/models/minimax_h3/Sol-H3)).
    ///
    /// MiniMax-H3 base plus a fused four-step adapter (FastH3 dense-datafree
    /// for T2V/I2V, lightx2v turbo for Ref2VA). Diffusers
    /// `set_timesteps(5)` after video shift 12 and audio shift 3: four
    /// forwards on the uniform grid. Attention is dense, as the Sol-H3 engine
    /// runs on one GPU (`engine.py` refuses Sol-Attn at world size 1); the
    /// engine's multi-GPU Sol policy is an explicit opt-in
    /// (`FASTVIDEO_H3_SOL_ATTN=1`, see [`super::sol`]). `vsa_sparsity=0` so
    /// MiniMax-H3 does not load `to_gate_compress`. The official RTX cell is
    /// [`Self::sol_h3_rtx`].
    pub fn sol_h3() -> Self {
        Self {
            dmd_denoising_steps: Vec::new(),
            num_inference_steps: 5,
            transformer_forwards: 4,
            video_scheduler_shift: 12.0,
            audio_scheduler_shift: 3.0,
            guidance_scale: 1.0,
            vsa_sparsity: 0.0,
            vsa_tile_size: 64,
            dense: true,
            sigma_source: H3SigmaSource::Uniform,
            explicit_sigmas: Vec::new(),
            fresh_noise: false,
            pdd: None,
            vsa_ref_keep_rate: None,
        }
    }

    /// Sol-H3-Spark Stage-1: same 4-step uniform grid as [`Self::sol_h3`],
    /// VSA 0.9 / tile 64, BF16. FastH3_VSA_DataFree LoRA at strength 1.0.
    /// Upstream W8A8 FP8 after the LoRA merge is not this path.
    pub fn sol_h3_spark() -> Self {
        Self {
            dmd_denoising_steps: Vec::new(),
            num_inference_steps: 5,
            transformer_forwards: 4,
            video_scheduler_shift: 12.0,
            audio_scheduler_shift: 3.0,
            guidance_scale: 1.0,
            vsa_sparsity: 0.9,
            vsa_tile_size: 64,
            dense: false,
            sigma_source: H3SigmaSource::Uniform,
            explicit_sigmas: Vec::new(),
            fresh_noise: false,
            pdd: None,
            vsa_ref_keep_rate: None,
        }
    }

    /// One-GPU official MiniMax-H3 cell from `models/minimax_h3.toml`
    /// `[rtx5090.policy]`: 50 sigma points, 49 forwards, video shift 12,
    /// audio shift 3. Sol-Attn (not VSA): first 10 forwards dense, first 2
    /// layers dense, tau 1.0, text-only sink. `dense` means "no VSA": the Sol
    /// route is chosen by [`super::sol::recipe_sol_attn_policy`], and
    /// `FASTVIDEO_H3_SOL_ATTN=off` falls back to plain dense attention.
    pub fn sol_h3_rtx() -> Self {
        Self {
            dmd_denoising_steps: Vec::new(),
            num_inference_steps: 50,
            transformer_forwards: 49,
            video_scheduler_shift: 12.0,
            audio_scheduler_shift: 3.0,
            guidance_scale: 1.0,
            vsa_sparsity: 0.0,
            vsa_tile_size: 64,
            dense: true,
            sigma_source: H3SigmaSource::Uniform,
            explicit_sigmas: Vec::new(),
            fresh_noise: false,
            pdd: None,
            vsa_ref_keep_rate: None,
        }
    }

    /// The base MiniMax-H3 checkpoint as MiniMax, diffusers and FastVideo run
    /// it (`basic_minimax_h3_ref2va.py --steps 50`, guidance 1.0): a uniform
    /// `points`-point grid (`points - 1` forwards) with the base shifts
    /// 12 / 3, dense attention, no adapter and no Sol route. `base` is the
    /// published 50-point grid (the Ref2VA max tier); `base-<N>step` takes
    /// N forwards on the same kind of grid (parity runs; FastVideo's
    /// `--steps N+1`).
    pub fn base(points: usize) -> Self {
        Self {
            num_inference_steps: points,
            transformer_forwards: points - 1,
            ..Self::sol_h3_rtx()
        }
    }

    /// LongLive-Plug `h3-plug-4step`: base MiniMax-H3 plus the Plug few-step
    /// LoRA (`Efficient-Large-Model/LongLive-Plug-MiniMax-H3-few-step`) on
    /// "its published four-forward configuration": `set_timesteps(5)` on the
    /// uniform grid, video shift 12, audio shift 3, no CFG
    /// (`infer_student_4step.py`, `provenance.json` `nfe 4`), dense
    /// attention, with the student's fresh-noise transition
    /// ([`Self::fresh_noise`]).
    pub fn plug_h3_4step() -> Self {
        Self {
            fresh_noise: true,
            pdd: None,
            vsa_ref_keep_rate: None,
            ..Self::sol_h3()
        }
    }

    /// LongLive-Plug `h3-plug-cfg`: base MiniMax-H3 plus the Plug CFG LoRA
    /// on the base 50-point grid (49 positive forwards, shifts 12 / 3); the
    /// adapter was regressed onto CFG-3 teacher trajectories on that grid
    /// (`training_config.json`).
    pub fn plug_h3_cfg() -> Self {
        Self::base(50)
    }

    /// Pika H3 Flex (`Pika-Labs/Pika-H3-Flex`, [`super::pika`]): base
    /// MiniMax-H3 plus the rank-128 task adapter as an unmerged branch,
    /// six forwards on the re-noise ladder — knots 1000/750/500/250/100/40
    /// (the manifests' knot list without its terminal 0) as DMD rungs
    /// under shifts 12 / 3, each step predicting `x0` and re-noising to
    /// the next knot ([`Self::fresh_noise`], the same transition the
    /// LongLive-Plug 4-step student runs; h3-rs `StepRule::Renoise`).
    /// Dense attention (the release ships no VSA gate), no CFG. The same
    /// contract serves both trunks; the recipe name picks the adapter
    /// (`pika-h3-flex` FL2VA, `pika-h3-flex-ref2va` Ref2VA).
    pub fn pika_h3_flex() -> Self {
        Self {
            dmd_denoising_steps: super::pika::PIKA_KNOTS.to_vec(),
            num_inference_steps: 7,
            transformer_forwards: 6,
            video_scheduler_shift: super::pika::PIKA_VIDEO_SHIFT,
            audio_scheduler_shift: super::pika::PIKA_AUDIO_SHIFT,
            guidance_scale: 1.0,
            vsa_sparsity: 0.0,
            vsa_tile_size: 64,
            dense: true,
            sigma_source: H3SigmaSource::Dmd,
            explicit_sigmas: Vec::new(),
            fresh_noise: true,
            pdd: None,
            vsa_ref_keep_rate: None,
        }
    }

    /// Open-H3-Regenerate-2K (`h3-regen-2k`, [`super::regen`]): base
    /// MiniMax-H3 plus the rank-576 LoRA as an unmerged branch and the Sharp
    /// curve AdaLN branches, three Euler forwards on the released explicit
    /// sigmas, guidance 1.0, dense attention (no VSA: the refiner was not
    /// trained with it; the release's `standard_fwd` is dense BF16). The
    /// shifts are inert — explicit sigmas are handed over as-is and the
    /// audio rows are clean silent conditioning.
    pub fn regen_2k() -> Self {
        Self {
            dmd_denoising_steps: Vec::new(),
            num_inference_steps: super::regen::REGEN_SIGMAS_3.len(),
            transformer_forwards: super::regen::REGEN_SIGMAS_3.len() - 1,
            video_scheduler_shift: 12.0,
            audio_scheduler_shift: 3.0,
            guidance_scale: 1.0,
            vsa_sparsity: 0.0,
            vsa_tile_size: 64,
            dense: true,
            sigma_source: H3SigmaSource::Explicit,
            explicit_sigmas: super::regen::REGEN_SIGMAS_3.to_vec(),
            fresh_noise: false,
            pdd: None,
            vsa_ref_keep_rate: None,
        }
    }

    /// MiniMax-H3 Turbo LoRA recipes ([`super::turbo_lora`]): base
    /// MiniMax-H3 with the adapter folded in, `forwards` evaluations on the
    /// uniform grid `linspace(1, 0, forwards + 1)` (diffusers
    /// `set_timesteps(forwards + 1)`; larry's `generate.py` `timesteps(n)`;
    /// lightx2v's `q_i = (N - i) / N`) with the adapter's shifts, dense
    /// attention, no CFG (the base is guidance-distilled).
    pub fn turbo_lora(lora: super::turbo_lora::TurboLora, forwards: usize) -> Self {
        let (video, audio) = lora.shifts();
        Self {
            dmd_denoising_steps: Vec::new(),
            num_inference_steps: forwards + 1,
            transformer_forwards: forwards,
            video_scheduler_shift: video,
            audio_scheduler_shift: audio,
            guidance_scale: 1.0,
            vsa_sparsity: 0.0,
            vsa_tile_size: 64,
            dense: true,
            sigma_source: H3SigmaSource::Uniform,
            explicit_sigmas: Vec::new(),
            fresh_noise: false,
            pdd: None,
            vsa_ref_keep_rate: None,
        }
    }

    /// Named recipe: `8step` / `v2`, `4step-vsa` / `preview-vsa`,
    /// `4step-dense` / `preview-dense`, `sol-h3` (and `sol-h3-ref2va`),
    /// `sol-h3-spark`, `sol-h3-rtx`, `base`, `base-<N>step`, and the
    /// LongLive-Plug `h3-plug-4step` / `h3-plug-cfg`.
    pub fn named(name: &str) -> Result<Self, String> {
        if let Some(n) = base_recipe_forwards(name) {
            return Ok(Self::base(n + 1));
        }
        if let Some(turbo) = super::turbo_lora::parse_turbo_recipe(name) {
            let (lora, forwards) = turbo?;
            return Ok(Self::turbo_lora(lora, forwards));
        }
        // VDN-H3 (docs/ports/vdn-h3.md §1.6): MiniMax-H3's uniform grid with
        // the base shifts 12 / 3, no CFG, `N + 1` sigma points for N forwards.
        // The attention is the hybrid's window softmax + linear branch, not
        // VSA or Sol: `dense` here means "no VSA".
        if let Some(n) = super::vdn::vdn_recipe_forwards(name) {
            return Ok(Self::base(n + 1));
        }
        match name {
            // FastH3 Trim's fastvideo_inference.json is the V2 contract verbatim:
            // the same 8 rungs, shifts 10 / 3, VSA 0.8 at tile 64.
            "8step" | "v2" | "fasth3-8step" | "trim-8step" | "fasth3-trim-8step" | "fasth3-trim" => {
                Ok(Self::fasth3_8step())
            }
            // The Trim's published NVFP4 DiT runs the same contract.
            n if is_trim_nvfp4_recipe(n) => Ok(Self::fasth3_8step()),
            // The FastH3 V2 / 4-step NVFP4 releases: their trees' own contracts.
            n if is_nvfp4_release_recipe(n) => {
                Ok(nvfp4_release_contract(n).unwrap_or_else(Self::fasth3_8step))
            }
            "4step-vsa" | "preview-vsa" | "fasth3-4step-vsa" => {
                Ok(Self::fasth3_preview_lora_vsa())
            }
            "4step-dense" | "preview-dense" | "fasth3-4step-dense" => {
                Ok(Self::fasth3_preview_lora_dense())
            }
            "sol-h3-spark" | "sol_h3_spark" => Ok(Self::sol_h3_spark()),
            "sol-h3-rtx" | "sol_h3_rtx" => Ok(Self::sol_h3_rtx()),
            "h3-plug-4step" => Ok(Self::plug_h3_4step()),
            n if super::pika::is_pika_recipe(n) => Ok(Self::pika_h3_flex()),
            // pi-H3 OrbitQuant W4A8 2-step (super::orbitquant): the contract
            // is unverified-from-receipts (no documented ladder); the device
            // loader refuses these recipes by name until the checkpoint
            // layout and schedule are verified on the weights volume.
            n if super::orbitquant::is_orbitquant_recipe(n) => {
                Ok(super::orbitquant::contract_unverified())
            }
            n if is_omni_recipe(n) => Ok(Self::fasth3_omni()),
            "h3-plug-cfg" => Ok(Self::plug_h3_cfg()),
            n if super::regen::is_regen_recipe(n) => Ok(Self::regen_2k()),
            "sol-h3" | "sol_h3" | "sol-h3-t2v" | "sol-h3-i2v" | "sol-h3-ref2va"
            | "sol_h3_ref2va" => Ok(Self::sol_h3()),
            other => Err(format!(
                "unknown H3 recipe '{other}' (8step|trim-8step|trim-8step-nvfp4[-fp4attn]|v2-nvfp4|4step-vsa-nvfp4|4step-vsa|4step-dense|sol-h3|sol-h3-spark|sol-h3-rtx|base|base-<N>step|h3-plug-4step|h3-plug-cfg|h3-regen-2k|larry-turbo[-<N>step]|lightx2v-turbo[-<N>step]|lightx2v-turbo-v0.1[-<N>step]|vdn-h3-<N>step|fasth3-omni-8step|pika-h3-flex|pika-h3-flex-ref2va|h3-pi-orbitquant-w4a8-2step|h3-pi-orbitquant-w4a8-ref2step)"
            )),
        }
    }
}

/// FastH3 Omni (`FastVideo/FastVideo-FastH3-Omni-8-Step-V1`), the PDD
/// Ref2VA checkpoint.
pub fn is_omni_recipe(name: &str) -> bool {
    matches!(
        name,
        "fasth3-omni-8step" | "fasth3-omni" | "omni-8step" | "h3-omni" | "omni"
    )
}

/// Forwards of a `base` / `base-<N>step` recipe name (`base` = 49, the
/// published 50-point grid); `None` for any other name.
/// FastH3 Trim served from its published NVFP4 DiT (docs/ports/h3-trim.md
/// §5): the V2 contract on the Trim, the block linears from the
/// `fasth3-trim-8step-nvfp4` tree.
pub fn is_trim_nvfp4_recipe(name: &str) -> bool {
    matches!(
        name,
        "trim-8step-nvfp4" | "fasth3-trim-8step-nvfp4" | "fasth3-trim-nvfp4" | "h3-trim-nvfp4"
    ) || is_trim_nvfp4_fp4attn_recipe(name)
}

/// The Trim NVFP4 with the VSA fine stage on sparse FP4 tensor cores: the
/// opt-in "fastest" H3 tier (owner decision 2026-10-14; 9.21 / 24.64 s denoise
/// at 480p / 768p on an RTX PRO 6000, about 20 GiB peak; a different model
/// from V2 and not gate-equivalent, docs/perf/h3-nvfp4-tier-options.md option
/// 7). The recipe turns the FP4 attention on (`FASTVIDEO_H3_VSA_FP4=1`
/// semantics: required, an error on a device without the kernel), so no
/// process-wide variable is needed; `FASTVIDEO_H3_VSA_FP4=0` still turns it off.
pub fn is_trim_nvfp4_fp4attn_recipe(name: &str) -> bool {
    matches!(
        name,
        "trim-8step-nvfp4-fp4attn" | "fasth3-trim-nvfp4-fast" | "h3-trim-nvfp4-fast"
    )
}

/// The contract of a FastH3 V2 / 4-step NVFP4 release recipe (the ModelOpt
/// `transformer/` and published NVFP4 `vae/` of the `fasth3-v2-nvfp4` /
/// `fasth3-4step-vsa-nvfp4` trees, docs/ports/fasth3-nvfp4.md): the
/// `fastvideo_inference.json` each tree publishes. V2: the 8-step V2
/// contract; 4-step: the Preview VSA full checkpoint's DMD ladder (VSA 0.9).
/// `None` for any other name.
pub fn nvfp4_release_contract(name: &str) -> Option<H3InferenceContract> {
    match name {
        "v2-nvfp4" | "fasth3-v2-nvfp4" | "h3-v2-nvfp4" => Some(H3InferenceContract::fasth3_8step()),
        "4step-vsa-nvfp4" | "fasth3-4step-vsa-nvfp4" | "h3-turbo-nvfp4" => {
            Some(H3InferenceContract::fasth3_4step_vsa())
        }
        _ => None,
    }
}

/// A FastH3 V2 / 4-step NVFP4 release recipe ([`nvfp4_release_contract`]).
pub fn is_nvfp4_release_recipe(name: &str) -> bool {
    nvfp4_release_contract(name).is_some()
}

pub fn base_recipe_forwards(name: &str) -> Option<usize> {
    if name == "base" {
        return Some(49);
    }
    let n: usize = name
        .strip_prefix("base-")?
        .strip_suffix("step")?
        .parse()
        .ok()?;
    (1..=99).contains(&n).then_some(n)
}

// ---- request geometry (`packing.py`) ---------------------------------------

pub const H3_FPS: usize = 24;
pub const H3_SHORT_EDGE: usize = 768;
pub const H3_MAX_PIXELS: usize = 768 * 1344;
pub const H3_CANVAS_MULTIPLE: usize = 32;
/// The long-edge cap at the 768 short edge (`H3_MAX_PIXELS = 768 * 1344`).
pub const H3_MAX_LONG_EDGE: usize = 1344;
/// The 480P short edge (MiniMax `resolution: 480P`, fal `480p`): 16:9 is
/// 832 x 480 (fal FL README "Geometry").
pub const H3_SHORT_EDGE_480P: usize = 480;
/// The opt-in 1080P tier (fal `resolution: "1080P"`), generated natively above
/// the trained pixel cap (docs/serve/h3-1080p-and-upscaler.md): the delivered
/// short edge. The generation canvas rounds it up to [`H3_CANVAS_SHORT_1080P`]
/// and the output is centre-cropped back (1920x1088 -> 1920x1080).
pub const H3_SHORT_EDGE_1080P: usize = 1080;
/// The 1080P tier's generation short edge (the next multiple of 32).
pub const H3_CANVAS_SHORT_1080P: usize = 1088;
/// The 1080P tier's pixel budget: 1088 x 1920, 2.02x [`H3_MAX_PIXELS`].
pub const H3_MAX_PIXELS_1080P: usize = 1088 * 1920;
/// Open-H3-Regenerate-2K's output pixel budget: 2560 x 1440 (the 1440
/// short edge at 16:9; [`super::regen::OUTPUT_MAX_PIXELS`]). Admitted for
/// that recipe only ([`check_canvas_regen`]); every other H3 path keeps
/// [`H3_MAX_PIXELS`] (or the 1080P tier's budget).
pub const H3_MAX_PIXELS_REGEN_2K: usize = 2560 * 1440;
/// The shortest clip [`H3Geometry`] admits: 4 s, which aligns to 107 frames.
/// MiniMax's own H3 grid is "107-362 frames in steps of 17" (its `duration`
/// is 4-15 s); 107 is `17 * 6 + 5`, 32 latents, one VAE decode chunk fewer
/// than 5 s. FastVideo stops at [`H3_FASTVIDEO_MIN_DURATION_S`].
pub const H3_MIN_DURATION_S: usize = 4;
/// FastVideo's `MINIMAX_H3_MIN_DURATION = 5.0` (`packing.py:27`): its
/// `/v1/videos` refuses clips that align below 124 frames. The FastVideo-
/// compatible API surface keeps this floor; MiniMax/fal requests use
/// [`H3_MIN_DURATION_S`].
pub const H3_FASTVIDEO_MIN_DURATION_S: usize = 5;
pub const H3_MAX_DURATION_S: usize = 15;
pub const H3_FRAMES_PER_CHUNK: usize = 17;
pub const H3_LATENTS_PER_CHUNK: usize = 5;
pub const H3_AUDIO_LATENTS_PER_SECOND: usize = 40;
pub const H3_AUDIO_CHANNELS: usize = 2;

/// Python's `round()`: half to even. Only ever applied to non-negative values.
fn py_round(x: f64) -> usize {
    x.round_ties_even() as usize
}

/// `resolve_canvas_size` (`packing.py:94-110`): `(height, width)` in pixels for
/// an aspect ratio. 768 short edge, capped at `768 * 1344` pixels, snapped to
/// multiples of 32. `16:9` gives `(768, 1344)`.
pub fn resolve_canvas_size(
    aspect_width: f64,
    aspect_height: f64,
) -> Result<(usize, usize), String> {
    resolve_canvas_size_short(aspect_width, aspect_height, H3_SHORT_EDGE)
}

/// [`resolve_canvas_size`] at another short edge (a positive multiple of 32,
/// at most 768). The pixel cap scales with it: the long edge is capped at
/// `1344 * short_edge / 768`, so 768 is exactly [`resolve_canvas_size`] and
/// 480 gives the 480P canvases: `16:9` is `(480, 832)`, `1:1` `(480, 480)`.
pub fn resolve_canvas_size_short(
    aspect_width: f64,
    aspect_height: f64,
    short_edge: usize,
) -> Result<(usize, usize), String> {
    let m = H3_CANVAS_MULTIPLE;
    if short_edge == 0 || !short_edge.is_multiple_of(m) || short_edge > H3_SHORT_EDGE {
        return Err(format!(
            "H3 short edge must be a positive multiple of {m} up to {H3_SHORT_EDGE}, got {short_edge}"
        ));
    }
    if aspect_width <= 0.0 || aspect_height <= 0.0 {
        return Err(format!(
            "aspect ratio must be positive, got {aspect_width}:{aspect_height}"
        ));
    }
    let ratio = aspect_width / aspect_height;
    if !(0.25..=4.0).contains(&ratio) {
        return Err(format!(
            "H3 supports 1:4 to 4:1, got {aspect_width}:{aspect_height}"
        ));
    }
    let short = short_edge as f64;
    let (mut width, mut height) = if ratio >= 1.0 {
        (short * ratio, short)
    } else {
        (short, short / ratio)
    };
    let max_pixels = short * (H3_MAX_LONG_EDGE as f64 * short / H3_SHORT_EDGE as f64);
    let area = width * height;
    if area > max_pixels {
        let scale = (max_pixels / area).powf(0.5);
        width *= scale;
        height *= scale;
    }
    let snap = |v: f64| (py_round(v / m as f64) * m).max(m);
    let (sh, sw) = (snap(height), snap(width));
    // `packing.py` rounds both sides to the nearest multiple, which can land
    // above the pixel cap (a 6:13 image: 704x1504 > 768x1344, which
    // `check_canvas` then refuses). At the standard ratios it never does;
    // elsewhere round one side down instead: the largest area within the
    // cap, then the closest aspect.
    let budget = max_pixels.floor() as usize;
    if sh * sw <= budget {
        return Ok((sh, sw));
    }
    let floor = |v: f64| (((v / m as f64).floor() as usize) * m).max(m);
    let (fh, fw) = (floor(height), floor(width));
    let best = [(sh, fw), (fh, sw), (fh, fw)]
        .into_iter()
        .filter(|&(h, w)| h * w <= budget && (0.25..=4.0).contains(&(w as f64 / h as f64)))
        .max_by(|&(ah, aw), &(bh, bw)| {
            let da = (aw as f64 / ah as f64 - ratio).abs();
            let db = (bw as f64 / bh as f64 - ratio).abs();
            (ah * aw).cmp(&(bh * bw)).then(db.total_cmp(&da))
        })
        .unwrap_or((fh, fw));
    Ok(best)
}

/// A requested canvas snapped the way [`resolve_canvas_size`] snaps: each side
/// to the nearest multiple of 32 (ties to even), then scaled down, keeping the
/// aspect, until it is within [`H3_MAX_PIXELS`].
pub fn snap_canvas(height: usize, width: usize) -> (usize, usize) {
    let m = H3_CANVAS_MULTIPLE;
    let snap = |v: f64| (py_round(v / m as f64) * m).max(m);
    let (mut h, mut w) = (snap(height as f64), snap(width as f64));
    while h * w > H3_MAX_PIXELS {
        let scale = (H3_MAX_PIXELS as f64 / (h * w) as f64).sqrt();
        let (nh, nw) = (
            (((h as f64 * scale) / m as f64).floor() as usize * m).max(m),
            (((w as f64 * scale) / m as f64).floor() as usize * m).max(m),
        );
        if (nh, nw) == (h, w) {
            break;
        }
        (h, w) = (nh, nw);
    }
    (h, w)
}

/// What an explicit `height x width` must satisfy (`packing.py`
/// `resolve_canvas_size`, whose outputs are exactly such canvases): both sides
/// positive multiples of 32, at most [`H3_MAX_PIXELS`] (768 x 1344), aspect
/// between 1:4 and 4:1. The error names the snapped canvas to ask for instead.
pub fn check_canvas(height: usize, width: usize) -> Result<(), String> {
    let (sh, sw) = snap_canvas(height.max(1), width.max(1));
    let hint = format!("nearest valid canvas: {sh}x{sw} (height x width)");
    let m = H3_CANVAS_MULTIPLE;
    if height == 0 || width == 0 || !height.is_multiple_of(m) || !width.is_multiple_of(m) {
        return Err(format!(
            "H3 height and width must be positive multiples of {m}, got {height}x{width}; {hint}"
        ));
    }
    if height * width > H3_MAX_PIXELS {
        return Err(format!(
            "H3 canvas {height}x{width} is {} pixels, above the {H3_MAX_PIXELS} ({H3_SHORT_EDGE}x1344) the model was trained to; {hint}",
            height * width
        ));
    }
    check_aspect(height, width)
}

fn check_aspect(height: usize, width: usize) -> Result<(), String> {
    let ratio = width as f64 / height as f64;
    if !(0.25..=4.0).contains(&ratio) {
        return Err(format!(
            "H3 supports aspect ratios 1:4 to 4:1, got {height}x{width}"
        ));
    }
    Ok(())
}

/// [`check_canvas`] for a server that serves the opt-in 1080P tier: a canvas
/// within [`H3_MAX_PIXELS`] passes as before, and one above it passes up to
/// [`H3_MAX_PIXELS_1080P`] (1088 x 1920). Same multiple-of-32 and aspect rules.
/// The model was not trained above 768 x 1344; the 1080P tier is validated in
/// docs/serve/h3-1080p-and-upscaler.md.
pub fn check_canvas_1080p(height: usize, width: usize) -> Result<(), String> {
    if height * width <= H3_MAX_PIXELS {
        return check_canvas(height, width);
    }
    let m = H3_CANVAS_MULTIPLE;
    if !height.is_multiple_of(m) || !width.is_multiple_of(m) {
        return Err(format!(
            "H3 height and width must be positive multiples of {m}, got {height}x{width}"
        ));
    }
    if height * width > H3_MAX_PIXELS_1080P {
        return Err(format!(
            "H3 canvas {height}x{width} is {} pixels, above the 1080P tier's {H3_MAX_PIXELS_1080P} ({H3_CANVAS_SHORT_1080P}x1920)",
            height * width
        ));
    }
    check_aspect(height, width)
}

/// [`check_canvas`] for Open-H3-Regenerate-2K's output canvas only: the
/// same multiple-of-32 and aspect rules, up to [`H3_MAX_PIXELS_REGEN_2K`]
/// (2560x1440 at 16:9, 1440x2560 at 9:16, 1440x1440 at 1:1). This admits
/// the 1440-short-edge canvas for the regen recipe and nothing else; the
/// pipeline additionally requires the canvas to be exactly the one the
/// draft's aspect derives ([`super::regen::regen_canvases`]).
pub fn check_canvas_regen(height: usize, width: usize) -> Result<(), String> {
    let m = H3_CANVAS_MULTIPLE;
    if height == 0 || width == 0 || !height.is_multiple_of(m) || !width.is_multiple_of(m) {
        return Err(format!(
            "h3 regen: height and width must be positive multiples of {m}, got {height}x{width}"
        ));
    }
    if height * width > H3_MAX_PIXELS_REGEN_2K {
        return Err(format!(
            "h3 regen: canvas {height}x{width} is {} pixels, above the Regen-2K budget {H3_MAX_PIXELS_REGEN_2K} (1440x2560)",
            height * width
        ));
    }
    check_aspect(height, width)
}

/// The delivered size of a 1080P-tier generation canvas `(height, width)`:
/// each side of [`H3_CANVAS_SHORT_1080P`] is centre-cropped to
/// [`H3_SHORT_EDGE_1080P`] (1088x1920 -> 1080x1920, 1088x1088 -> 1080x1080,
/// 1088x1440 -> 1080x1440). Other sides (21:9 is 960x2176) are kept.
pub fn delivered_1080p(height: usize, width: usize) -> (usize, usize) {
    let crop = |v: usize| {
        if v == H3_CANVAS_SHORT_1080P {
            H3_SHORT_EDGE_1080P
        } else {
            v
        }
    };
    (crop(height), crop(width))
}

/// `align_num_frames`: round up to the next `17 n + 5`.
pub fn align_num_frames(num_frames: usize) -> usize {
    let mut n = num_frames.max(1);
    while n % H3_FRAMES_PER_CHUNK != H3_LATENTS_PER_CHUNK {
        n += 1;
    }
    n
}

/// `video_latent_num_frames`: `17 n + 5` pixel frames are `5 n + 2` latents.
pub fn video_latent_num_frames(aligned_frames: usize) -> Result<usize, String> {
    if aligned_frames % H3_FRAMES_PER_CHUNK != H3_LATENTS_PER_CHUNK {
        return Err(format!("num_frames must be 17 n + 5, got {aligned_frames}"));
    }
    Ok((aligned_frames - H3_LATENTS_PER_CHUNK) / H3_FRAMES_PER_CHUNK * H3_LATENTS_PER_CHUNK + 2)
}

/// `audio_latent_num_frames`: `round(frames / 24 * 40)` latents per channel.
pub fn audio_latent_num_frames(aligned_frames: usize) -> usize {
    py_round(aligned_frames as f64 / H3_FPS as f64 * H3_AUDIO_LATENTS_PER_SECOND as f64)
}

/// Everything about one T2AV request's shapes that does not depend on the
/// prompt. The packed sequence is `[text | audio | video]`; with no keyframes
/// there are no condition rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H3Geometry {
    pub height: usize,
    pub width: usize,
    /// Aligned pixel frames, `17 n + 5`.
    pub num_frames: usize,
    pub latent_frames: usize,
    pub latent_height: usize,
    pub latent_width: usize,
    /// Audio latents per stereo channel.
    pub audio_latents: usize,
    /// Patch grid `(t, h, w)` of the video rows; also the VSA video grid.
    pub token_grid: (usize, usize, usize),
}

impl H3Geometry {
    /// `requested_frames` is aligned up and must land in the 4 to 15 second
    /// window (107 to 362 frames) of MiniMax's H3 grid. FastVideo's own floor
    /// is 5 s (124 frames, [`H3_FASTVIDEO_MIN_DURATION_S`]); callers that
    /// promise FastVideo parity check that themselves.
    pub fn new(height: usize, width: usize, requested_frames: usize) -> Result<Self, String> {
        let vae = H3VideoVaeConfig::fasth3_8step();
        let dit = H3TransformerConfig::fasth3_8step();
        let m = H3_CANVAS_MULTIPLE;
        let (rem_h, rem_w) = (height % m, width % m);
        if height == 0 || width == 0 || rem_h != 0 || rem_w != 0 {
            return Err(format!(
                "height and width must be positive multiples of {m}, got {height}x{width}"
            ));
        }
        let num_frames = align_num_frames(requested_frames);
        let (lo, hi) = (
            align_num_frames(H3_MIN_DURATION_S * H3_FPS),
            align_num_frames(H3_MAX_DURATION_S * H3_FPS),
        );
        if num_frames < lo || num_frames > hi {
            return Err(format!(
                "aligned num_frames {num_frames} is outside {lo}..={hi}"
            ));
        }
        let ratio = vae.spatial_compression_ratio();
        let (latent_height, latent_width) = (height / ratio, width / ratio);
        let latent_frames = video_latent_num_frames(num_frames)?;
        let [pt, ph, pw] = dit.patch_size;
        if latent_frames % pt != 0 || latent_height % ph != 0 || latent_width % pw != 0 {
            return Err(format!(
                "latents {latent_frames}x{latent_height}x{latent_width} not divisible by the patch"
            ));
        }
        Ok(Self {
            height,
            width,
            num_frames,
            latent_frames,
            latent_height,
            latent_width,
            audio_latents: audio_latent_num_frames(num_frames),
            token_grid: (latent_frames / pt, latent_height / ph, latent_width / pw),
        })
    }

    /// [`Self::new`] for an explicit canvas, validated by [`check_canvas`].
    pub fn checked(height: usize, width: usize, requested_frames: usize) -> Result<Self, String> {
        check_canvas(height, width)?;
        Self::new(height, width, requested_frames)
    }

    /// [`Self::new`] validated by [`check_canvas_1080p`]: the 1080P tier's
    /// canvases (up to 1088 x 1920) as well as the trained ones.
    pub fn checked_1080p(
        height: usize,
        width: usize,
        requested_frames: usize,
    ) -> Result<Self, String> {
        check_canvas_1080p(height, width)?;
        Self::new(height, width, requested_frames)
    }

    /// [`Self::new`] validated by [`check_canvas_regen`]: Open-H3-
    /// Regenerate-2K's 1440-short-edge output canvases (up to 2560 x 1440)
    /// as well as the trained ones. For that recipe only; the frame count
    /// is still the caller's to hold to the padded draft's 124.
    pub fn checked_regen(
        height: usize,
        width: usize,
        requested_frames: usize,
    ) -> Result<Self, String> {
        check_canvas_regen(height, width)?;
        Self::new(height, width, requested_frames)
    }

    /// The default 16:9 canvas for a duration in whole seconds.
    pub fn default_16x9(seconds: usize) -> Result<Self, String> {
        let (height, width) = resolve_canvas_size(16.0, 9.0)?;
        Self::new(height, width, seconds * H3_FPS)
    }

    pub fn video_rows(&self) -> usize {
        self.token_grid.0 * self.token_grid.1 * self.token_grid.2
    }

    /// Left channel rows then right channel rows.
    pub fn audio_rows(&self) -> usize {
        self.audio_latents * H3_AUDIO_CHANNELS
    }

    /// Packed length for a prompt of `text_tokens` tokens. No padding rows: the
    /// reference pads only inside VSA tiles, never the sequence.
    pub fn sequence_length(&self, text_tokens: usize) -> usize {
        text_tokens + self.audio_rows() + self.video_rows()
    }

    /// Output samples per channel: `800 * audio_latents`.
    pub fn audio_samples(&self) -> usize {
        self.audio_latents * H3AudioVaeConfig::fasth3_8step().hop_length()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_recipes_are_the_uniform_grid_without_an_adapter() {
        let base = H3InferenceContract::named("base").unwrap();
        assert_eq!(
            (base.num_inference_steps, base.transformer_forwards),
            (50, 49)
        );
        assert_eq!(
            (base.video_scheduler_shift, base.audio_scheduler_shift),
            (12.0, 3.0)
        );
        assert!(base.dense && base.vsa_sparsity == 0.0 && base.guidance_scale == 1.0);
        assert_eq!(base.sigma_source, H3SigmaSource::Uniform);
        let four = H3InferenceContract::named("base-4step").unwrap();
        assert_eq!(
            (four.num_inference_steps, four.transformer_forwards),
            (5, 4)
        );
        assert_eq!(base_recipe_forwards("base-0step"), None);
        assert_eq!(base_recipe_forwards("base-x"), None);
        assert_eq!(base_recipe_forwards("sol-h3"), None);
        assert!(!crate::h3::lora::is_sol_h3_recipe("base"));
    }

    #[test]
    fn explicit_canvases_are_checked_and_snapped() {
        // The default and the GB10 480p cell are valid as given.
        assert!(check_canvas(768, 1344).is_ok());
        assert!(check_canvas(480, 832).is_ok());
        assert!(check_canvas(1344, 768).is_ok());
        let g = H3Geometry::checked(480, 832, 124).unwrap();
        assert_eq!(g.num_frames, 124);
        assert_eq!(g.token_grid, (37, 15, 26));
        // Not a multiple of 32: refused, with the snapped canvas named.
        let e = check_canvas(720, 1280).unwrap_err();
        assert!(e.contains("704x1280"), "{e}");
        // 720 / 32 = 22.5 rounds half to even, as `packing.py` does.
        assert_eq!(snap_canvas(720, 1280), (704, 1280));
        // Above 768 x 1344: refused, and the hint fits the budget.
        let e = check_canvas(1088, 1920).unwrap_err();
        assert!(e.contains("above"), "{e}");
        let (h, w) = snap_canvas(1088, 1920);
        assert!(h * w <= H3_MAX_PIXELS && h % 32 == 0 && w % 32 == 0);
        assert!(check_canvas(h, w).is_ok());
        // Aspect outside 1:4..4:1.
        assert!(check_canvas(128, 640).is_err());
        assert!(check_canvas(0, 640).is_err());
        // Frame counts outside 5..15 s stay refused by the geometry.
        assert!(H3Geometry::checked(480, 832, 24).is_err());
    }

    #[test]
    fn the_1080p_tier_admits_its_canvases_only() {
        // The trained canvases pass unchanged, with the same hints.
        assert!(check_canvas_1080p(768, 1344).is_ok());
        assert!(check_canvas_1080p(720, 1280)
            .unwrap_err()
            .contains("704x1280"));
        // 16:9, 9:16, 1:1, 4:3 at the 1088 short edge; 21:9 in the budget.
        for (h, w) in [
            (1088, 1920),
            (1920, 1088),
            (1088, 1088),
            (1088, 1440),
            (960, 2176),
        ] {
            assert!(check_canvas_1080p(h, w).is_ok(), "{h}x{w}");
            assert!(
                check_canvas(h, w).is_err(),
                "{h}x{w} is above the trained cap"
            );
        }
        let g = H3Geometry::checked_1080p(1088, 1920, 124).unwrap();
        assert_eq!(g.token_grid, (37, 34, 60));
        assert!(H3Geometry::checked(1088, 1920, 124).is_err());
        // Above the tier, off the multiple, or outside the aspect range.
        assert!(check_canvas_1080p(1088, 1952)
            .unwrap_err()
            .contains("1080P"));
        assert!(check_canvas_1080p(1080, 1920)
            .unwrap_err()
            .contains("multiples"));
        assert!(check_canvas_1080p(1440, 1440).is_ok());
        assert!(check_canvas_1080p(1472, 1472).is_err());
        assert!(check_canvas_1080p(544, 2176).is_ok());
        assert!(check_canvas_1080p(512, 2176).is_err());
        // Delivered sizes: 1088 sides crop to 1080.
        assert_eq!(delivered_1080p(1088, 1920), (1080, 1920));
        assert_eq!(delivered_1080p(1920, 1088), (1920, 1080));
        assert_eq!(delivered_1080p(1088, 1088), (1080, 1080));
        assert_eq!(delivered_1080p(960, 2176), (960, 2176));
    }

    #[test]
    fn regen_canvas_admits_only_the_2k_budget() {
        // The released output canvases, which every other check refuses.
        for (h, w) in [(1440, 2560), (2560, 1440), (1440, 1440), (960, 3840)] {
            assert!(check_canvas_regen(h, w).is_ok(), "{h}x{w}");
            assert!(
                check_canvas(h, w).is_err(),
                "{h}x{w} is above the trained cap"
            );
        }
        let g = H3Geometry::checked_regen(1440, 2560, 124).unwrap();
        assert_eq!(g.token_grid, (37, 45, 80));
        assert_eq!(g.audio_latents, 207);
        // Above the budget, off the multiple, or outside the aspect range.
        assert!(check_canvas_regen(1440, 2592)
            .unwrap_err()
            .contains("Regen-2K budget"));
        assert!(check_canvas_regen(1440, 2550)
            .unwrap_err()
            .contains("multiples"));
        assert!(check_canvas_regen(512, 2560).is_err());
        assert!(check_canvas_regen(0, 2560).is_err());
    }

    #[test]
    fn transformer_numbers() {
        let c = H3TransformerConfig::fasth3_8step();
        assert_eq!(c.inner_dim(), 7168);
        assert_eq!(c.video_patch_dim(), 96);
        assert_eq!(c.rotary_dim(), 96);
        assert!(c.rotary_dim() <= c.attention_head_dim);
        // Checkpoint shape of transformer_blocks.N.adaln_proj.linear.weight is [96768, 2688].
        assert_eq!(c.adaln_out_dim(), 96_768);
        assert_eq!(c.time_embed_dim * 2, c.time_embed_hidden_dim);
        let inv = c.rope_inv_freq();
        assert_eq!(inv.len(), 16);
        assert_eq!(inv[0], 1.0);
        // theta^(-1/16) and theta^(-15/16) for theta = 1e4.
        assert!((inv[1] - 0.562_341_3).abs() < 1e-6);
        assert!((inv[15] - 1.778_279_4e-4).abs() < 1e-9);
    }

    #[test]
    fn video_vae_numbers() {
        let c = H3VideoVaeConfig::fasth3_8step();
        assert_eq!(c.spatial_compression_ratio(), 16);
        assert_eq!(c.temporal_compression_ratio(), 4);
        assert_eq!(c.decoder_dim(), 2048);
        assert_eq!(c.decoder_rotary_dim(), 48);
        assert_eq!(c.decoder_patch_dim(), 3072);
        assert_eq!(c.frame_pre_padding(), 3);
        assert_eq!(c.tokens_chunk_size(), 5);
        assert_eq!(c.token_overlap(), 2);
        assert_eq!(c.frame_overlap(), 5);
        assert_eq!(c.latents_mean.len(), c.latent_channels);
        assert!(c.latents_std.iter().all(|&s| s > 0.0));
    }

    #[test]
    fn temporal_decode_plan_matches_reference() {
        // Values from running the Python `_temporal_decode_plan` arithmetic.
        let c = H3VideoVaeConfig::fasth3_8step();
        assert_eq!(c.temporal_decode_plan(37), (0, 7, 124));
        assert_eq!(c.temporal_decode_plan(72), (0, 14, 243));
        assert_eq!(c.temporal_decode_plan(107), (0, 21, 362));
        assert_eq!(c.temporal_decode_plan(7), (0, 1, 22));
        // A lone keyframe latent and the 2-latent minimum both pad.
        assert_eq!(c.temporal_decode_plan(1), (6, 1, 1));
        assert_eq!(c.temporal_decode_plan(2), (5, 1, 5));
        for n in 1..=21 {
            assert_eq!(c.temporal_decode_plan(5 * n + 2), (0, n, 17 * n + 5));
        }
    }

    #[test]
    fn spatial_tiles_at_768p() {
        let c = H3VideoVaeConfig::fasth3_8step();
        let (ys, yo) = c.split_tiles(768);
        assert_eq!(ys, vec![0, 160, 336, 512]);
        assert_eq!(yo, vec![96, 80, 80]);
        let (xs, xo) = c.split_tiles(1344);
        assert_eq!(xs, vec![0, 176, 352, 528, 704, 896, 1088]);
        assert_eq!(xo, vec![80, 80, 80, 80, 64, 64]);
        // The last tile ends exactly at the canvas edge; starts stay latent-aligned.
        assert_eq!(ys[ys.len() - 1] + 256, 768);
        assert_eq!(xs[xs.len() - 1] + 256, 1344);
        assert!(ys.iter().chain(&xs).all(|s| s % 16 == 0));
        assert_eq!(c.split_tiles(256), (vec![0], vec![]));
    }

    #[test]
    fn audio_vae_numbers() {
        let c = H3AudioVaeConfig::fasth3_8step();
        assert_eq!(c.hop_length(), 800);
        assert_eq!(c.encoder_rates.iter().product::<usize>(), 800);
        assert_eq!(c.latents_per_second(), 40);
        assert_eq!(c.upsampler_channels(0), (1024, 512));
        assert_eq!(c.upsampler_channels(6), (16, 8));
        let mut len = 207;
        for i in 0..7 {
            let next = c.upsampler_out_len(i, len);
            assert_eq!(next, len * c.decoder_rates[i], "stage {i}");
            len = next;
        }
        assert_eq!(len, 207 * 800);
    }

    #[test]
    fn text_encoder_numbers() {
        let c = H3TextEncoderConfig::fasth3_8step();
        assert_eq!(c.layers_to_run(), 50);
        assert_eq!(c.gqa_groups(), 8);
        assert_eq!(c.num_attention_heads * c.head_dim, 8192);
        assert_eq!(c.num_key_value_heads * c.head_dim, 1024);
        assert_eq!(c.mrope_section.iter().sum::<usize>() * 2, c.head_dim);
        assert_eq!(c.hidden_size, H3TransformerConfig::fasth3_8step().text_dim);
        let inv = c.rope_inv_freq();
        assert_eq!(inv.len(), 64);
        assert_eq!(inv[0], 1.0);
    }

    #[test]
    fn contract_is_consistent() {
        for c in [
            H3InferenceContract::fasth3_8step(),
            H3InferenceContract::fasth3_4step_vsa(),
            H3InferenceContract::fasth3_4step_dense(),
        ] {
            assert_eq!(c.sigma_source, H3SigmaSource::Dmd);
            assert_eq!(c.dmd_denoising_steps.len(), c.transformer_forwards);
            assert_eq!(c.num_inference_steps, c.transformer_forwards + 1);
            assert!(c.dmd_denoising_steps.windows(2).all(|w| w[0] > w[1]));
            let j = super::super::schedule::H3JointSchedule::from_contract(&c).unwrap();
            assert_eq!(j.num_steps(), c.transformer_forwards);
        }
        let sol = H3InferenceContract::sol_h3();
        assert_eq!(sol.sigma_source, H3SigmaSource::Uniform);
        // One GPU: dense, and no VSA gate even with FASTVIDEO_H3_SOL_ATTN=off.
        assert!(sol.dense);
        assert_eq!(sol.vsa_sparsity, 0.0);
        assert!(sol.dmd_denoising_steps.is_empty());
        assert_eq!(
            super::super::schedule::H3JointSchedule::from_contract(&sol)
                .unwrap()
                .num_steps(),
            4
        );
        assert_eq!(H3InferenceContract::named("sol-h3-ref2va").unwrap(), sol);
        let spark = H3InferenceContract::named("sol-h3-spark").unwrap();
        assert_eq!(spark, H3InferenceContract::sol_h3_spark());
        assert_eq!(spark.vsa_sparsity, 0.9);
        assert_eq!(spark.vsa_tile_size, 64);
        assert!(!spark.dense);
        let rtx = H3InferenceContract::sol_h3_rtx();
        assert_eq!(rtx.transformer_forwards, 49);
        assert_eq!(rtx.num_inference_steps, 50);
        assert!(rtx.dense);
        assert_eq!(rtx.vsa_sparsity, 0.0);
        assert_eq!(H3InferenceContract::named("sol-h3-rtx").unwrap(), rtx);
        assert!(!H3InferenceContract::fasth3_4step_vsa().dense);
        assert!(H3InferenceContract::fasth3_4step_dense().dense);
        assert_eq!(H3InferenceContract::fasth3_4step_vsa().vsa_sparsity, 0.9);
        // The named Preview recipes are the LoRA-on-base launcher contract.
        let lora_vsa = H3InferenceContract::named("preview-vsa").unwrap();
        assert_eq!(lora_vsa, H3InferenceContract::fasth3_preview_lora_vsa());
        assert_eq!(H3InferenceContract::named("4step-vsa").unwrap(), lora_vsa);
        assert_eq!(lora_vsa.sigma_source, H3SigmaSource::Uniform);
        assert!(!lora_vsa.dense);
        assert_eq!((lora_vsa.vsa_sparsity, lora_vsa.vsa_tile_size), (0.9, 64));
        let lora_dense = H3InferenceContract::named("4step-dense").unwrap();
        assert_eq!(lora_dense, H3InferenceContract::fasth3_preview_lora_dense());
        assert!(lora_dense.dense);
        assert_eq!(lora_dense.vsa_sparsity, 0.0);
        for c in [&lora_vsa, &lora_dense] {
            assert_eq!((c.num_inference_steps, c.transformer_forwards), (5, 4));
            assert_eq!(
                (c.video_scheduler_shift, c.audio_scheduler_shift),
                (12.0, 3.0)
            );
            let j = super::super::schedule::H3JointSchedule::from_contract(c).unwrap();
            // Same grid as Sol-H3 (uniform 5 points, shifts 12 / 3).
            assert_eq!(
                j.video.sigmas,
                super::super::schedule::H3JointSchedule::from_contract(&sol)
                    .unwrap()
                    .video
                    .sigmas
            );
        }
        assert!(H3InferenceContract::named("nope").is_err());
    }

    #[test]
    fn canvas_resolution() {
        assert_eq!(resolve_canvas_size(16.0, 9.0).unwrap(), (768, 1344));
        assert_eq!(resolve_canvas_size(9.0, 16.0).unwrap(), (1344, 768));
        assert_eq!(resolve_canvas_size(1.0, 1.0).unwrap(), (768, 768));
        assert_eq!(resolve_canvas_size(4.0, 3.0).unwrap(), (768, 1024));
        assert_eq!(resolve_canvas_size(21.0, 9.0).unwrap(), (672, 1536));
        assert!(resolve_canvas_size(5.0, 1.0).is_err());
        // Nearest-multiple rounding above the cap rounds a side down instead
        // (a 6:13 portrait used to give 1504x704, refused by `check_canvas`).
        assert_eq!(resolve_canvas_size(6.0, 13.0).unwrap(), (1504, 672));
        for (aw, ah) in [
            (6.0, 13.0),
            (5.0, 9.0),
            (3.0, 11.0),
            (7.0, 15.0),
            (13.0, 6.0),
            (1.0, 4.0),
            (4.0, 1.0),
        ] {
            let (h, w) = resolve_canvas_size(aw, ah).unwrap();
            assert!(check_canvas(h, w).is_ok(), "{aw}:{ah} -> {h}x{w}");
        }
        // Every aspect in range resolves to a canvas `check_canvas` accepts.
        for n in 1..=64u32 {
            for d in 1..=64u32 {
                let r = f64::from(n) / f64::from(d);
                if !(0.25..=4.0).contains(&r) {
                    continue;
                }
                for short in [H3_SHORT_EDGE, H3_SHORT_EDGE_480P] {
                    let (h, w) =
                        resolve_canvas_size_short(f64::from(n), f64::from(d), short).unwrap();
                    assert!(check_canvas(h, w).is_ok(), "{n}:{d} at {short} -> {h}x{w}");
                }
            }
        }
    }

    #[test]
    fn trim_config_is_h3_with_42_blocks_and_a_rank16_basis() {
        let base = H3TransformerConfig::fasth3_8step();
        let trim = H3TransformerConfig::fasth3_trim_8step();
        assert_eq!(trim.num_layers, 42);
        assert_eq!(trim.adaln_rank, Some(16));
        assert_eq!(trim.adaln_in_dim(), 16);
        assert_eq!(base.adaln_in_dim(), 2688);
        assert!(trim.is_pruned() && !base.is_pruned());
        assert_eq!(trim.adaln_out_dim(), 96768);
        // Dropped: 6, 7, 9, 13, 15, 16, 22, 23 (the model card's "eight blocks").
        let dropped: Vec<usize> = (0..50)
            .filter(|b| !FASTH3_TRIM_KEPT_BLOCKS.contains(b))
            .collect();
        assert_eq!(dropped, [6, 7, 9, 13, 15, 16, 22, 23]);
        // Every dim but the three pruning fields is H3's.
        let same = H3TransformerConfig {
            num_layers: 50,
            adaln_rank: None,
            kept_block_indices: (0..50).collect(),
            ..trim.clone()
        };
        assert_eq!(same, base);
        let parsed = base
            .clone()
            .with_pruning(
                42,
                Some(50),
                Some(FASTH3_TRIM_KEPT_BLOCKS.to_vec()),
                Some(16),
            )
            .unwrap();
        assert_eq!(parsed, trim);
        // An unpruned config.json (no extra fields) keeps the base.
        assert_eq!(
            base.clone().with_pruning(50, None, None, None).unwrap(),
            base
        );
    }

    #[test]
    fn trim_pruning_fields_are_checked() {
        let base = H3TransformerConfig::fasth3_8step();
        let kept = FASTH3_TRIM_KEPT_BLOCKS.to_vec();
        assert!(base
            .clone()
            .with_pruning(41, Some(50), Some(kept.clone()), Some(16))
            .is_err());
        let mut unsorted = kept.clone();
        unsorted.swap(3, 4);
        assert!(base
            .clone()
            .with_pruning(42, Some(50), Some(unsorted), Some(16))
            .is_err());
        assert!(base
            .clone()
            .with_pruning(42, Some(49), Some(kept.clone()), Some(16))
            .is_err());
        assert!(base
            .clone()
            .with_pruning(42, Some(50), Some(kept.clone()), Some(0))
            .is_err());
        assert!(base
            .clone()
            .with_pruning(42, Some(50), Some(kept), Some(2689))
            .is_err());
        assert!(base.with_pruning(0, None, None, None).is_err());
    }

    #[test]
    fn trim_vae_is_the_h3_vae_with_26_decoder_blocks() {
        let base = H3VideoVaeConfig::fasth3_8step();
        let trim = H3VideoVaeConfig::fasth3_trim_8step();
        assert_eq!(trim.decoder_num_layers, 26);
        assert_eq!(
            H3VideoVaeConfig {
                decoder_num_layers: 36,
                ..trim.clone()
            },
            base
        );
        // Same chunking, so the same decoded frame counts.
        assert_eq!(trim.temporal_decode_plan(37), base.temporal_decode_plan(37));
    }

    /// The NVFP4 tier's recipes run their trees' published contracts; the
    /// Trim "fastest" recipe is a Trim NVFP4 recipe with FP4 attention.
    #[test]
    fn nvfp4_release_recipes_run_their_published_contracts() {
        for name in ["v2-nvfp4", "fasth3-v2-nvfp4", "h3-v2-nvfp4"] {
            assert_eq!(
                H3InferenceContract::named(name).unwrap(),
                H3InferenceContract::fasth3_8step(),
                "{name}"
            );
            assert!(is_nvfp4_release_recipe(name) && !is_trim_nvfp4_recipe(name));
        }
        for name in [
            "4step-vsa-nvfp4",
            "fasth3-4step-vsa-nvfp4",
            "h3-turbo-nvfp4",
        ] {
            let c = H3InferenceContract::named(name).unwrap();
            assert_eq!(c, H3InferenceContract::fasth3_4step_vsa(), "{name}");
            assert_eq!(
                (c.dmd_denoising_steps.as_slice(), c.vsa_sparsity),
                (&[999, 749, 500, 250][..], 0.9)
            );
            assert!(is_nvfp4_release_recipe(name) && !is_trim_nvfp4_recipe(name));
            // Not the Preview LoRA recipe: the release is the merged model.
            assert!(crate::h3::lora::FastH3PreviewVariant::from_recipe(name).is_none());
        }
        for name in [
            "trim-8step-nvfp4-fp4attn",
            "fasth3-trim-nvfp4-fast",
            "h3-trim-nvfp4-fast",
        ] {
            assert!(
                is_trim_nvfp4_recipe(name) && is_trim_nvfp4_fp4attn_recipe(name),
                "{name}"
            );
            assert_eq!(
                H3InferenceContract::named(name).unwrap(),
                H3InferenceContract::fasth3_8step()
            );
        }
        assert!(
            !is_trim_nvfp4_fp4attn_recipe("trim-8step-nvfp4")
                && !is_nvfp4_release_recipe("4step-vsa")
        );
    }

    #[test]
    fn trim_recipe_is_the_v2_contract() {
        for name in [
            "trim-8step",
            "fasth3-trim-8step",
            "fasth3-trim",
            "trim-8step-nvfp4",
            "fasth3-trim-nvfp4",
        ] {
            assert_eq!(
                H3InferenceContract::named(name).unwrap(),
                H3InferenceContract::fasth3_8step(),
                "{name}"
            );
        }
        let c = H3InferenceContract::fasth3_8step();
        assert_eq!(
            c.dmd_denoising_steps,
            [999, 874, 749, 624, 500, 375, 250, 125]
        );
        assert_eq!(
            (c.video_scheduler_shift, c.audio_scheduler_shift),
            (10.0, 3.0)
        );
        assert_eq!((c.vsa_sparsity, c.vsa_tile_size, c.dense), (0.8, 64, false));
        assert_eq!(
            (
                c.transformer_forwards,
                c.num_inference_steps,
                c.guidance_scale
            ),
            (8, 9, 1.0)
        );
    }

    #[test]
    fn frame_alignment() {
        assert_eq!(align_num_frames(120), 124);
        assert_eq!(align_num_frames(124), 124);
        assert_eq!(align_num_frames(240), 243);
        assert_eq!(align_num_frames(360), 362);
        assert_eq!(video_latent_num_frames(124).unwrap(), 37);
        assert_eq!(video_latent_num_frames(362).unwrap(), 107);
        assert!(video_latent_num_frames(120).is_err());
        assert_eq!(audio_latent_num_frames(124), 207);
        assert_eq!(audio_latent_num_frames(243), 405);
        assert_eq!(audio_latent_num_frames(362), 603);
    }

    #[test]
    fn five_and_fifteen_second_sequences() {
        let g5 = H3Geometry::default_16x9(5).unwrap();
        assert_eq!((g5.height, g5.width, g5.num_frames), (768, 1344, 124));
        assert_eq!(
            (g5.latent_frames, g5.latent_height, g5.latent_width),
            (37, 48, 84)
        );
        assert_eq!(g5.token_grid, (37, 24, 42));
        assert_eq!(g5.video_rows(), 37_296);
        assert_eq!(g5.audio_rows(), 414);
        assert_eq!(g5.sequence_length(0), 37_710);
        assert_eq!(g5.sequence_length(256), 37_966);
        assert_eq!(g5.audio_samples(), 165_600);

        let g15 = H3Geometry::default_16x9(15).unwrap();
        assert_eq!(
            (g15.num_frames, g15.latent_frames, g15.audio_latents),
            (362, 107, 603)
        );
        assert_eq!(g15.video_rows(), 107_856);
        assert_eq!(g15.sequence_length(0), 109_062);
        assert_eq!(g15.sequence_length(256), 109_318);

        // Four seconds aligns to 107 frames (MiniMax's floor); three do not fit.
        let g4 = H3Geometry::default_16x9(4).unwrap();
        assert_eq!((g4.num_frames, g4.latent_frames), (107, 32));
        assert_eq!(g4.token_grid, (32, 24, 42));
        assert!(H3Geometry::default_16x9(3).is_err());
        assert!(H3Geometry::new(768, 1344, 106).is_ok());
        assert!(H3Geometry::new(768, 1344, 90).is_err());
        assert!(H3Geometry::default_16x9(16).is_err());
        assert!(H3Geometry::new(770, 1344, 124).is_err());
    }

    #[test]
    fn the_480p_canvas_scales_the_768_rule() {
        // 768 is exactly the existing resolver.
        for (aw, ah) in [
            (16.0, 9.0),
            (9.0, 16.0),
            (1.0, 1.0),
            (4.0, 3.0),
            (21.0, 9.0),
            (4.0, 1.0),
        ] {
            assert_eq!(
                resolve_canvas_size_short(aw, ah, H3_SHORT_EDGE).unwrap(),
                resolve_canvas_size(aw, ah).unwrap()
            );
        }
        assert_eq!(resolve_canvas_size(16.0, 9.0).unwrap(), (768, 1344));
        // 480P: fal's stated 832x480 at 16:9, and every canvas a valid one.
        let cases = [
            ((16.0, 9.0), (480, 832)),
            ((9.0, 16.0), (832, 480)),
            ((1.0, 1.0), (480, 480)),
            ((4.0, 3.0), (480, 640)),
            ((3.0, 4.0), (640, 480)),
            ((21.0, 9.0), (416, 960)),
        ];
        for ((aw, ah), want) in cases {
            let got = resolve_canvas_size_short(aw, ah, H3_SHORT_EDGE_480P).unwrap();
            assert_eq!(got, want, "{aw}:{ah}");
            assert!(check_canvas(got.0, got.1).is_ok());
            let g = H3Geometry::checked(got.0, got.1, 4 * H3_FPS).unwrap();
            assert_eq!(g.num_frames, 107);
        }
        assert!(resolve_canvas_size_short(16.0, 9.0, 500).is_err());
        assert!(resolve_canvas_size_short(16.0, 9.0, 800).is_err());
        assert!(resolve_canvas_size_short(16.0, 9.0, 0).is_err());
    }

    #[test]
    fn four_seconds_at_480p_is_the_minimax_minimum() {
        let (h, w) = resolve_canvas_size_short(16.0, 9.0, H3_SHORT_EDGE_480P).unwrap();
        let g = H3Geometry::new(h, w, H3_MIN_DURATION_S * H3_FPS).unwrap();
        assert_eq!((g.height, g.width, g.num_frames), (480, 832, 107));
        assert_eq!(
            (g.latent_frames, g.latent_height, g.latent_width),
            (32, 30, 52)
        );
        assert_eq!(g.audio_latents, 178);
        assert_eq!(
            H3VideoVaeConfig::fasth3_8step().temporal_decode_plan(32),
            (0, 6, 107)
        );
        // FastVideo's floor is still reported for the parity surface.
        assert_eq!(align_num_frames(H3_FASTVIDEO_MIN_DURATION_S * H3_FPS), 124);
    }
    #[test]
    fn plug_contracts_match_the_released_runners() {
        use super::super::schedule::H3JointSchedule;
        let four = H3InferenceContract::named("h3-plug-4step").unwrap();
        assert_eq!(four, H3InferenceContract::plug_h3_4step());
        // infer_student_4step.py: num_inference_steps=5 -> 4 forwards, shifts 12 / 3.
        assert_eq!(
            (four.num_inference_steps, four.transformer_forwards),
            (5, 4)
        );
        assert_eq!(
            (four.video_scheduler_shift, four.audio_scheduler_shift),
            (12.0, 3.0)
        );
        assert_eq!(four.guidance_scale, 1.0);
        assert_eq!(four.sigma_source, H3SigmaSource::Uniform);
        assert!(four.dense && four.vsa_sparsity == 0.0);
        assert!(four.fresh_noise);
        // The grid is Sol-H3's (the same published four-forward grid); only the
        // transition differs.
        let sol = H3InferenceContract::sol_h3();
        assert!(!sol.fresh_noise);
        assert_eq!(
            H3InferenceContract {
                fresh_noise: false,
                pdd: None,
                vsa_ref_keep_rate: None,
                ..four.clone()
            },
            sol
        );
        let s = H3JointSchedule::from_contract(&four).unwrap();
        assert!(s.fresh_noise);
        assert_eq!(s.num_steps(), 4);
        assert_eq!(*s.video.sigmas.last().unwrap(), 0.0);

        let cfg = H3InferenceContract::named("h3-plug-cfg").unwrap();
        assert_eq!(cfg, H3InferenceContract::base(50));
        assert_eq!(
            (cfg.num_inference_steps, cfg.transformer_forwards),
            (50, 49)
        );
        assert_eq!(cfg.guidance_scale, 1.0);
        assert!(!cfg.fresh_noise);
        assert!(!H3JointSchedule::from_contract(&cfg).unwrap().fresh_noise);
        for name in crate::plug::PLUG_RECIPES
            .iter()
            .filter(|n| n.starts_with("h3-"))
        {
            assert!(H3InferenceContract::named(name).is_ok(), "{name}");
        }
    }

    #[test]
    fn pika_contract_is_the_six_forward_renoise_ladder() {
        use super::super::schedule::H3JointSchedule;
        for name in ["pika-h3-flex", "pika-h3-flex-ref2va"] {
            let c = H3InferenceContract::named(name).unwrap();
            assert_eq!(c, H3InferenceContract::pika_h3_flex());
            assert_eq!((c.num_inference_steps, c.transformer_forwards), (7, 6));
            assert_eq!(c.dmd_denoising_steps, vec![1000, 750, 500, 250, 100, 40]);
            assert_eq!(
                (c.video_scheduler_shift, c.audio_scheduler_shift),
                (12.0, 3.0)
            );
            assert!(c.dense && c.vsa_sparsity == 0.0 && c.fresh_noise);
            let s = H3JointSchedule::from_contract(&c).unwrap();
            assert!(s.fresh_noise);
            assert_eq!(s.num_steps(), 6);
            // Knot 1000 shifts to sigma 1 (t = 0); terminal sigma is 0.
            assert_eq!(s.video.sigmas[0], 1.0);
            assert_eq!(*s.video.sigmas.last().unwrap(), 0.0);
            assert_eq!(*s.audio.sigmas.last().unwrap(), 0.0);
            // Sigmas strictly decrease on both modalities.
            for sched in [&s.video, &s.audio] {
                assert!(sched.sigmas.windows(2).all(|w| w[0] > w[1]));
            }
        }
    }
}
