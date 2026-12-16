//! BiSeNet face parsing (zllrunning/face-parsing.PyTorch, as vendored in
//! `musetalk/utils/face_parsing/model.py` + `resnet.py`): ResNet18 context
//! path, attention refinement, feature fusion, 19-class output.
//!
//! Only the main output head (`conv_out`) is loaded and run; the aux heads
//! (`conv_out16`, `conv_out32`) are computed upstream and discarded, so
//! their weights may be present in the safetensors and are ignored here.
//! The redundant `resnet18-5c106cde.pth` initializer is not needed: the
//! full `79999_iter.pth` state_dict carries `cp.resnet.*` (fetch script
//! must verify that; if it does not, loading fails loudly on the first
//! missing key, which is the correct outcome).
//!
//! Input is the expanded face crop resized to 512x512, ImageNet-normalized
//! (blend.rs prepares it). Output logits are `[1, 19, 64, 64]` on host;
//! blend.rs bilinear-upsamples (align_corners=True, as upstream
//! `F.interpolate`) and argmaxes on the fly instead of materializing
//! `[19, 512, 512]`.

use super::layers::{global_avg_pool, max_pool3_stride2, msg, relu, BatchNorm, Conv2d};
use crate::rt::tensor::{CudaTensor, Result};
use crate::rt::weights::WeightMap;

/// ConvBNReLU: bias-free conv, BatchNorm (folded), ReLU.
struct ConvBnRelu {
    conv: Conv2d,
    bn: BatchNorm,
}

impl ConvBnRelu {
    fn load(
        map: &WeightMap,
        prefix: &str,
        cin: usize,
        cout: usize,
        k: usize,
        stride: usize,
        pad: usize,
    ) -> Result<Self> {
        Ok(Self {
            conv: Conv2d::load(
                map,
                &format!("{prefix}.conv"),
                cin,
                cout,
                k,
                stride,
                pad,
                false,
            )?,
            bn: BatchNorm::load(map, &format!("{prefix}.bn"), cout)?,
        })
    }

    fn forward(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        Ok(relu(&self.bn.forward(&self.conv.forward(xs)?)?))
    }
}

/// ResNet18 BasicBlock (conv3x3-BN-ReLU, conv3x3-BN, shortcut, ReLU).
struct BasicBlock {
    conv1: Conv2d,
    bn1: BatchNorm,
    conv2: Conv2d,
    bn2: BatchNorm,
    downsample: Option<(Conv2d, BatchNorm)>,
}

impl BasicBlock {
    fn load(map: &WeightMap, prefix: &str, cin: usize, cout: usize, stride: usize) -> Result<Self> {
        Ok(Self {
            conv1: Conv2d::load(
                map,
                &format!("{prefix}.conv1"),
                cin,
                cout,
                3,
                stride,
                1,
                false,
            )?,
            bn1: BatchNorm::load(map, &format!("{prefix}.bn1"), cout)?,
            conv2: Conv2d::load(map, &format!("{prefix}.conv2"), cout, cout, 3, 1, 1, false)?,
            bn2: BatchNorm::load(map, &format!("{prefix}.bn2"), cout)?,
            downsample: if cin != cout || stride != 1 {
                Some((
                    Conv2d::load(
                        map,
                        &format!("{prefix}.downsample.0"),
                        cin,
                        cout,
                        1,
                        stride,
                        0,
                        false,
                    )?,
                    BatchNorm::load(map, &format!("{prefix}.downsample.1"), cout)?,
                ))
            } else {
                None
            },
        })
    }

    fn forward(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        let h = relu(&self.bn1.forward(&self.conv1.forward(xs)?)?);
        let h = self.bn2.forward(&self.conv2.forward(&h)?)?;
        let shortcut = match &self.downsample {
            Some((conv, bn)) => bn.forward(&conv.forward(xs)?)?,
            None => xs.clone(),
        };
        Ok(relu(&shortcut.add(&h)?))
    }
}

fn layer(
    map: &WeightMap,
    prefix: &str,
    cin: usize,
    cout: usize,
    stride: usize,
) -> Result<Vec<BasicBlock>> {
    Ok(vec![
        BasicBlock::load(map, &format!("{prefix}.0"), cin, cout, stride)?,
        BasicBlock::load(map, &format!("{prefix}.1"), cout, cout, 1)?,
    ])
}

fn run_layer(blocks: &[BasicBlock], xs: &CudaTensor) -> Result<CudaTensor> {
    let mut x = xs.clone();
    for b in blocks {
        x = b.forward(&x)?;
    }
    Ok(x)
}

/// AttentionRefinementModule: ConvBNReLU, global-pool -> 1x1 conv -> BN ->
/// sigmoid channel gate, multiply.
struct Arm {
    conv: ConvBnRelu,
    conv_atten: Conv2d,
    bn_atten: BatchNorm,
}

impl Arm {
    fn load(map: &WeightMap, prefix: &str, cin: usize, cout: usize) -> Result<Self> {
        Ok(Self {
            conv: ConvBnRelu::load(map, &format!("{prefix}.conv"), cin, cout, 3, 1, 1)?,
            conv_atten: Conv2d::load(
                map,
                &format!("{prefix}.conv_atten"),
                cout,
                cout,
                1,
                1,
                0,
                false,
            )?,
            bn_atten: BatchNorm::load(map, &format!("{prefix}.bn_atten"), cout)?,
        })
    }

    fn forward(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        let feat = self.conv.forward(xs)?;
        let atten = global_avg_pool(&feat)?;
        let atten = self.bn_atten.forward(&self.conv_atten.forward(&atten)?)?;
        let atten = atten.try_sigmoid()?;
        feat.mul(&atten)
    }
}

/// FeatureFusionModule(256, 256): cat spatial+context, ConvBNReLU 1x1,
/// SE-style gate (pool -> 1x1 -> ReLU -> 1x1 -> sigmoid), residual.
struct Ffm {
    convblk: ConvBnRelu,
    conv1: Conv2d,
    conv2: Conv2d,
}

impl Ffm {
    fn load(map: &WeightMap) -> Result<Self> {
        Ok(Self {
            convblk: ConvBnRelu::load(map, "ffm.convblk", 256, 256, 1, 1, 0)?,
            conv1: Conv2d::load(map, "ffm.conv1", 256, 64, 1, 1, 0, false)?,
            conv2: Conv2d::load(map, "ffm.conv2", 64, 256, 1, 1, 0, false)?,
        })
    }

    fn forward(&self, fsp: &CudaTensor, fcp: &CudaTensor) -> Result<CudaTensor> {
        let fcat = CudaTensor::cat(&[fsp, fcp], 1)?;
        let feat = self.convblk.forward(&fcat)?;
        let atten = global_avg_pool(&feat)?;
        let atten = relu(&self.conv1.forward(&atten)?);
        let atten = self.conv2.forward(&atten)?.try_sigmoid()?;
        feat.mul(&atten)?.add(&feat)
    }
}

pub struct BiSeNet {
    // ResNet18 context path (cp.resnet.*)
    conv1: Conv2d,
    bn1: BatchNorm,
    layer1: Vec<BasicBlock>,
    layer2: Vec<BasicBlock>,
    layer3: Vec<BasicBlock>,
    layer4: Vec<BasicBlock>,
    // Context path heads (cp.*)
    arm16: Arm,
    arm32: Arm,
    conv_head32: ConvBnRelu,
    conv_head16: ConvBnRelu,
    conv_avg: ConvBnRelu,
    ffm: Ffm,
    // Main output head only (conv_out.*); aux heads intentionally not loaded.
    out_conv: ConvBnRelu,
    out_conv_out: Conv2d,
}

impl BiSeNet {
    pub fn load(map: &WeightMap) -> Result<Self> {
        if !map.contains("cp.resnet.conv1.weight") {
            return Err(msg(
                "MuseTalk bisenet: cp.resnet.conv1.weight missing (full 79999_iter state_dict required)",
            ));
        }
        Ok(Self {
            conv1: Conv2d::load(map, "cp.resnet.conv1", 3, 64, 7, 2, 3, false)?,
            bn1: BatchNorm::load(map, "cp.resnet.bn1", 64)?,
            layer1: layer(map, "cp.resnet.layer1", 64, 64, 1)?,
            layer2: layer(map, "cp.resnet.layer2", 64, 128, 2)?,
            layer3: layer(map, "cp.resnet.layer3", 128, 256, 2)?,
            layer4: layer(map, "cp.resnet.layer4", 256, 512, 2)?,
            arm16: Arm::load(map, "cp.arm16", 256, 128)?,
            arm32: Arm::load(map, "cp.arm32", 512, 128)?,
            conv_head32: ConvBnRelu::load(map, "cp.conv_head32", 128, 128, 3, 1, 1)?,
            conv_head16: ConvBnRelu::load(map, "cp.conv_head16", 128, 128, 3, 1, 1)?,
            conv_avg: ConvBnRelu::load(map, "cp.conv_avg", 512, 128, 1, 1, 0)?,
            ffm: Ffm::load(map)?,
            out_conv: ConvBnRelu::load(map, "conv_out.conv", 256, 256, 3, 1, 1)?,
            out_conv_out: Conv2d::load(map, "conv_out.conv_out", 256, 19, 1, 1, 0, false)?,
        })
    }

    /// `[1, 3, 512, 512]` normalized -> host logits `[19, 64, 64]`
    /// flattened (class-major). Batch is 1: masks are per-frame host work
    /// in the pipeline, matching upstream's per-frame blending.
    pub fn forward_logits(&self, xs: &CudaTensor) -> Result<Vec<f32>> {
        if xs.shape != [1, 3, 512, 512] {
            return Err(msg(format!(
                "bisenet wants [1,3,512,512], got {:?}",
                xs.shape
            )));
        }
        // ResNet18: 512 -> conv s2 256 -> maxpool 128 -> layer1 128
        // -> layer2 (feat8) 64 -> layer3 (feat16) 32 -> layer4 (feat32) 16.
        let x = relu(&self.bn1.forward(&self.conv1.forward(xs)?)?);
        let x = max_pool3_stride2(&x)?;
        let x = run_layer(&self.layer1, &x)?;
        let feat8 = run_layer(&self.layer2, &x)?; // [1,128,64,64]
        let feat16 = run_layer(&self.layer3, &feat8)?; // [1,256,32,32]
        let feat32 = run_layer(&self.layer4, &feat16)?; // [1,512,16,16]

        // ContextPath.
        let avg = self.conv_avg.forward(&global_avg_pool(&feat32)?)?;
        let avg_up = avg.upsample_nearest2d(16, 16)?;
        let feat32_sum = self.arm32.forward(&feat32)?.add(&avg_up)?;
        let feat32_up = self
            .conv_head32
            .forward(&feat32_sum.upsample_nearest2d(32, 32)?)?;
        let feat16_sum = self.arm16.forward(&feat16)?.add(&feat32_up)?;
        let feat_cp8 = self
            .conv_head16
            .forward(&feat16_sum.upsample_nearest2d(64, 64)?)?; // [1,128,64,64]

        // Spatial path is feat8 itself upstream ("here self.sp is deleted").
        let feat_fuse = self.ffm.forward(&feat8, &feat_cp8)?; // [1,256,64,64]
        let logits = self
            .out_conv_out
            .forward(&self.out_conv.forward(&feat_fuse)?)?;
        if logits.shape != [1, 19, 64, 64] {
            return Err(msg(format!("bisenet logits {:?}", logits.shape)));
        }
        Ok(logits.host_cow()?.into_owned())
    }
}
