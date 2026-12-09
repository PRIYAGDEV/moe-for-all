//! Pure-Rust ggml block dequantizers for all tensor types present in
//! `Qwen4-35B-A3B-UD-IQ3_XXS`:
//!   - `F32` (0), `F16` (1), `BF16` (30)
//!   - `Q8_0` (8)
//!   - `Q4_K` (12), `Q6_K` (14)
//!   - `IQ3_XXS` (18), `IQ4_NL` (20), `IQ3_S` (21), `IQ4_XS` (23)
//!
//! Lookup tables and bit-unpacking match `ggml-org/llama.cpp`
//! (`ggml/src/ggml-common.h` and `ggml/src/ggml-quants.c`).

use crate::EngineError;
use candle_core::{Device, Tensor};
use half::{bf16, f16};
use rayon::prelude::*;

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_IQ3_XXS: u32 = 18;
pub const GGML_TYPE_IQ4_NL: u32 = 20;
pub const GGML_TYPE_IQ3_S: u32 = 21;
pub const GGML_TYPE_IQ4_XS: u32 = 23;
pub const GGML_TYPE_BF16: u32 = 30;

const QK8_0: usize = 32;
const QK4_NL: usize = 32;
const QK_K: usize = 256;

/// Quantized 256-element activation block matching ggml `block_q8_K` (`QK_K = 256`).
#[repr(C)]
#[derive(Clone, Debug, PartialEq)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

/// Quantize an `f32` activation vector (`x.len() % 256 == 0`) into `Q8_K`
/// blocks once per matvec, matching ggml's `quantize_row_q8_K_ref`.
pub fn quantize_f32_to_q8_k(x: &[f32]) -> Vec<BlockQ8K> {
    assert_eq!(
        x.len() % QK_K,
        0,
        "quantize_f32_to_q8_k input len {} must be divisible by 256",
        x.len()
    );
    let mut out = Vec::with_capacity(x.len() / QK_K);
    for blk in x.chunks_exact(QK_K) {
        let mut max = 0.0_f32;
        let mut amax = 0.0_f32;
        for &v in blk {
            let av = v.abs();
            if av > amax {
                amax = av;
                max = v;
            }
        }
        if amax == 0.0 {
            out.push(BlockQ8K {
                d: 0.0,
                qs: [0; 256],
                bsums: [0; 16],
            });
            continue;
        }
        let iscale = -127.0_f32 / max;
        let d = 1.0_f32 / iscale;
        let mut qs = [0i8; 256];
        let mut bsums = [0i16; 16];
        for (j, &xv) in blk.iter().enumerate() {
            let q = (iscale * xv).round().clamp(-127.0, 127.0) as i8;
            qs[j] = q;
            bsums[j >> 4] += q as i16;
        }
        out.push(BlockQ8K { d, qs, bsums });
    }
    out
}

const KMASK_IQ2XS: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

const KSIGNS_IQ2XS: [u8; 128] = [
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
];

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

const IQ3XXS_GRID: [u32; 256] = [
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
];

const IQ3S_GRID: [u32; 512] = [
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
];

/// Number of scalar elements per ggml block for `ggml_type`.
pub fn block_size(ggml_type: u32) -> Result<usize, EngineError> {
    match ggml_type {
        GGML_TYPE_F32 | GGML_TYPE_F16 | GGML_TYPE_BF16 => Ok(1),
        GGML_TYPE_Q8_0 => Ok(QK8_0),
        GGML_TYPE_IQ4_NL => Ok(QK4_NL),
        GGML_TYPE_Q4_K
        | GGML_TYPE_Q6_K
        | GGML_TYPE_IQ3_XXS
        | GGML_TYPE_IQ3_S
        | GGML_TYPE_IQ4_XS => Ok(QK_K),
        other => Err(EngineError::UnsupportedDequantType(other)),
    }
}

/// Byte size of one ggml block for `ggml_type`.
pub fn type_byte_size(ggml_type: u32) -> Result<usize, EngineError> {
    match ggml_type {
        GGML_TYPE_F32 => Ok(4),
        GGML_TYPE_F16 | GGML_TYPE_BF16 => Ok(2),
        GGML_TYPE_Q8_0 => Ok(34),
        GGML_TYPE_Q4_K => Ok(144),
        GGML_TYPE_Q6_K => Ok(210),
        GGML_TYPE_IQ3_XXS => Ok(98),
        GGML_TYPE_IQ4_NL => Ok(18),
        GGML_TYPE_IQ3_S => Ok(110),
        GGML_TYPE_IQ4_XS => Ok(136),
        other => Err(EngineError::UnsupportedDequantType(other)),
    }
}

/// Exact byte size of a contiguous row (or flat buffer) of `num_elems` elements.
pub fn row_byte_size(ggml_type: u32, num_elems: usize) -> Result<usize, EngineError> {
    let bs = block_size(ggml_type)?;
    let tbs = type_byte_size(ggml_type)?;
    if num_elems % bs != 0 {
        return Err(EngineError::InvalidShape(format!(
            "element count {} is not divisible by block_size {} for ggml_type {}",
            num_elems, bs, ggml_type
        )));
    }
    (num_elems / bs).checked_mul(tbs).ok_or_else(|| {
        EngineError::InvalidShape(format!(
            "row byte size overflow for {} elements of ggml_type {}",
            num_elems, ggml_type
        ))
    })
}

#[inline]
fn f16_le(bytes: &[u8]) -> f32 {
    f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize a packed ggml buffer `src` of type `ggml_type` into `dst` (`f32`).
pub fn dequantize_row(ggml_type: u32, src: &[u8], dst: &mut [f32]) -> Result<(), EngineError> {
    let expected_bytes = row_byte_size(ggml_type, dst.len())?;
    if src.len() != expected_bytes {
        return Err(EngineError::InvalidShape(format!(
            "source buffer length {} does not match expected {} bytes for {} elements (ggml_type {})",
            src.len(),
            expected_bytes,
            dst.len(),
            ggml_type
        )));
    }

    match ggml_type {
        GGML_TYPE_F32 => {
            for (chunk, out) in src.chunks_exact(4).zip(dst.iter_mut()) {
                *out = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        GGML_TYPE_F16 => {
            for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                *out = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
            }
        }
        GGML_TYPE_BF16 => {
            for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                *out = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
            }
        }
        GGML_TYPE_Q8_0 => {
            for (block, out) in src.chunks_exact(34).zip(dst.chunks_exact_mut(QK8_0)) {
                let d = f16_le(&block[0..2]);
                for (q, y) in block[2..34].iter().zip(out.iter_mut()) {
                    *y = ((*q as i8) as f32) * d;
                }
            }
        }
        GGML_TYPE_Q4_K => {
            for (block, out) in src.chunks_exact(144).zip(dst.chunks_exact_mut(QK_K)) {
                let d = f16_le(&block[0..2]);
                let dmin = f16_le(&block[2..4]);
                let scales = &block[4..16];
                let qs = &block[16..144];
                for j_blk in 0..4 {
                    let is = j_blk * 2;
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let q = &qs[j_blk * 32..(j_blk + 1) * 32];
                    let y = &mut out[j_blk * 64..(j_blk + 1) * 64];
                    for l in 0..32 {
                        y[l] = d1 * ((q[l] & 0x0F) as f32) - min1;
                        y[l + 32] = d2 * ((q[l] >> 4) as f32) - min2;
                    }
                }
            }
        }
        GGML_TYPE_Q6_K => {
            for (block, out) in src.chunks_exact(210).zip(dst.chunks_exact_mut(QK_K)) {
                let ql_all = &block[0..128];
                let qh_all = &block[128..192];
                let sc_all = &block[192..208];
                let d = f16_le(&block[208..210]);
                for half_idx in 0..2 {
                    let ql = &ql_all[half_idx * 64..];
                    let qh = &qh_all[half_idx * 32..];
                    let sc = &sc_all[half_idx * 8..];
                    let y = &mut out[half_idx * 128..(half_idx + 1) * 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i8) - 32;
                        let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i8) - 32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8) - 32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8) - 32;
                        y[l] = d * ((sc[is] as i8) as f32) * (q1 as f32);
                        y[l + 32] = d * ((sc[is + 2] as i8) as f32) * (q2 as f32);
                        y[l + 64] = d * ((sc[is + 4] as i8) as f32) * (q3 as f32);
                        y[l + 96] = d * ((sc[is + 6] as i8) as f32) * (q4 as f32);
                    }
                }
            }
        }
        GGML_TYPE_IQ4_NL => {
            for (block, out) in src.chunks_exact(18).zip(dst.chunks_exact_mut(QK4_NL)) {
                let d = f16_le(&block[0..2]);
                let qs = &block[2..18];
                for j in 0..16 {
                    out[j] = d * (KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32);
                    out[j + 16] = d * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
                }
            }
        }
        GGML_TYPE_IQ4_XS => {
            for (block, out) in src.chunks_exact(136).zip(dst.chunks_exact_mut(QK_K)) {
                let d = f16_le(&block[0..2]);
                let scales_h = u16::from_le_bytes([block[2], block[3]]);
                let scales_l = &block[4..8];
                let qs_all = &block[8..136];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                        | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * ((ls - 32) as f32);
                    let qs = &qs_all[ib * 16..(ib + 1) * 16];
                    let y = &mut out[ib * 32..(ib + 1) * 32];
                    for j in 0..16 {
                        y[j] = dl * (KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32);
                        y[j + 16] = dl * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
                    }
                }
            }
        }
        GGML_TYPE_IQ3_XXS => {
            for (block, out) in src.chunks_exact(98).zip(dst.chunks_exact_mut(QK_K)) {
                let d = f16_le(&block[0..2]);
                let qs_all = &block[2..66];
                let scales_and_signs = &block[66..98];
                for ib32 in 0..8 {
                    let s = &scales_and_signs[ib32 * 4..ib32 * 4 + 4];
                    let aux32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                    let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
                    let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
                    for l in 0..4 {
                        let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                        let grid1 = IQ3XXS_GRID[qs[2 * l] as usize].to_le_bytes();
                        let grid2 = IQ3XXS_GRID[qs[2 * l + 1] as usize].to_le_bytes();
                        let y = &mut out[ib32 * 32 + l * 8..ib32 * 32 + (l + 1) * 8];
                        for j in 0..4 {
                            let s1 = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                            let s2 = if (signs & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                            y[j] = db * (grid1[j] as f32) * s1;
                            y[j + 4] = db * (grid2[j] as f32) * s2;
                        }
                    }
                }
            }
        }
        GGML_TYPE_IQ3_S => {
            for (block, out) in src.chunks_exact(110).zip(dst.chunks_exact_mut(QK_K)) {
                let d = f16_le(&block[0..2]);
                let qs_all = &block[2..66];
                let qh_all = &block[66..74];
                let signs_all = &block[74..106];
                let scales = &block[106..110];
                for pair in 0..4 {
                    let db1 = d * ((1 + 2 * ((scales[pair] & 0x0F) as i32)) as f32);
                    let db2 = d * ((1 + 2 * ((scales[pair] >> 4) as i32)) as f32);

                    let qs1 = &qs_all[pair * 16..pair * 16 + 8];
                    let qh0 = qh_all[pair * 2] as usize;
                    let signs1 = &signs_all[pair * 8..pair * 8 + 4];
                    let y1 = &mut out[pair * 64..pair * 64 + 32];
                    for l in 0..4 {
                        let idx1 = (qs1[2 * l] as usize) | ((qh0 << (8 - 2 * l)) & 256);
                        let idx2 = (qs1[2 * l + 1] as usize) | ((qh0 << (7 - 2 * l)) & 256);
                        let grid1 = IQ3S_GRID[idx1].to_le_bytes();
                        let grid2 = IQ3S_GRID[idx2].to_le_bytes();
                        for j in 0..4 {
                            let s1 = if (signs1[l] & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                            let s2 = if (signs1[l] & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                            y1[l * 8 + j] = db1 * (grid1[j] as f32) * s1;
                            y1[l * 8 + j + 4] = db1 * (grid2[j] as f32) * s2;
                        }
                    }

                    let qs2 = &qs_all[pair * 16 + 8..pair * 16 + 16];
                    let qh1 = qh_all[pair * 2 + 1] as usize;
                    let signs2 = &signs_all[pair * 8 + 4..pair * 8 + 8];
                    let y2 = &mut out[pair * 64 + 32..pair * 64 + 64];
                    for l in 0..4 {
                        let idx1 = (qs2[2 * l] as usize) | ((qh1 << (8 - 2 * l)) & 256);
                        let idx2 = (qs2[2 * l + 1] as usize) | ((qh1 << (7 - 2 * l)) & 256);
                        let grid1 = IQ3S_GRID[idx1].to_le_bytes();
                        let grid2 = IQ3S_GRID[idx2].to_le_bytes();
                        for j in 0..4 {
                            let s1 = if (signs2[l] & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                            let s2 = if (signs2[l] & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                            y2[l * 8 + j] = db2 * (grid1[j] as f32) * s1;
                            y2[l * 8 + j + 4] = db2 * (grid2[j] as f32) * s2;
                        }
                    }
                }
            }
        }
        other => return Err(EngineError::UnsupportedDequantType(other)),
    }

    Ok(())
}

/// Dequantize raw ggml tensor `bytes` with GGUF `dims` (`[ne0, ne1, ...]`,
/// innermost dimension first) into a row-major `candle_core::Tensor` (`f32`)
/// with reversed Candle shape `[..., ne1, ne0]`.
pub fn dequantize_to_candle_tensor(
    bytes: &[u8],
    dims: &[u64],
    ggml_type: u32,
    device: &Device,
) -> Result<Tensor, EngineError> {
    if dims.is_empty() {
        return Err(EngineError::InvalidShape("tensor dims cannot be empty".into()));
    }
    let mut total_elems: usize = 1;
    for &d in dims {
        let d_usize = usize::try_from(d).map_err(|_| {
            EngineError::InvalidShape(format!("dimension {} exceeds usize", d))
        })?;
        total_elems = total_elems.checked_mul(d_usize).ok_or_else(|| {
            EngineError::InvalidShape("tensor element count overflow".into())
        })?;
    }
    let mut dst = vec![0.0_f32; total_elems];
    dequantize_row(ggml_type, bytes, &mut dst)?;
    let candle_shape: Vec<usize> = dims.iter().rev().map(|&d| d as usize).collect();
    Ok(Tensor::from_vec(dst, candle_shape, device)?)
}

#[cfg(target_arch = "x86_64")]
mod avx2_kernels {
    use super::{
        f16_le, get_scale_min_k4, BlockQ8K, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL,
    };
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot_f32(src: &[u8], x: &[f32]) -> f32 {
        let chunks = x.len() / 8;
        let src_ptr = src.as_ptr() as *const f32;
        let x_ptr = x.as_ptr();
        let mut acc = _mm256_setzero_ps();
        for i in 0..chunks {
            let va = _mm256_loadu_ps(src_ptr.add(i * 8));
            let vx = _mm256_loadu_ps(x_ptr.add(i * 8));
            acc = _mm256_fmadd_ps(va, vx, acc);
        }
        let mut sum = hsum256_ps(acc);
        for (i, &xv) in x.iter().enumerate().skip(chunks * 8) {
            let b = &src[i * 4..i * 4 + 4];
            sum += f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * xv;
        }
        sum
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot_q8_0(src: &[u8], x: &[f32]) -> f32 {
        let mut total_acc = _mm256_setzero_ps();
        for (block, x_blk) in src.chunks_exact(34).zip(x.chunks_exact(32)) {
            let d = f16_le(&block[0..2]);
            let q_ptr = block[2..34].as_ptr();
            let x_ptr = x_blk.as_ptr();
            let mut blk_acc = _mm256_setzero_ps();
            for k in 0..4 {
                let q8 = _mm_loadl_epi64(q_ptr.add(k * 8) as *const __m128i);
                let q32 = _mm256_cvtepi8_epi32(q8);
                let qf = _mm256_cvtepi32_ps(q32);
                let xf = _mm256_loadu_ps(x_ptr.add(k * 8));
                blk_acc = _mm256_fmadd_ps(qf, xf, blk_acc);
            }
            total_acc = _mm256_fmadd_ps(blk_acc, _mm256_set1_ps(d), total_acc);
        }
        hsum256_ps(total_acc)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot_q4_k(src: &[u8], x: &[f32]) -> f32 {
        let mask_low4 = _mm256_set1_epi32(0x0F);
        let mut total_acc = _mm256_setzero_ps();
        for (block, x_blk) in src.chunks_exact(144).zip(x.chunks_exact(256)) {
            let d = f16_le(&block[0..2]);
            let dmin = f16_le(&block[2..4]);
            let scales = &block[4..16];
            let qs = &block[16..144];
            for j_blk in 0..4 {
                let is = j_blk * 2;
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let d1 = d * (sc1 as f32);
                let min1 = dmin * (m1 as f32);
                let d2 = d * (sc2 as f32);
                let min2 = dmin * (m2 as f32);

                let q_ptr = qs[j_blk * 32..].as_ptr();
                let x_ptr = x_blk[j_blk * 64..].as_ptr();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut sx1 = _mm256_setzero_ps();
                let mut sx2 = _mm256_setzero_ps();

                for k8 in 0..4 {
                    let l = k8 * 8;
                    let qv = _mm256_cvtepu8_epi32(_mm_loadl_epi64(q_ptr.add(l) as *const __m128i));
                    let q_lo = _mm256_cvtepi32_ps(_mm256_and_si256(qv, mask_low4));
                    let q_hi = _mm256_cvtepi32_ps(_mm256_srli_epi32::<4>(qv));
                    let x1 = _mm256_loadu_ps(x_ptr.add(l));
                    let x2 = _mm256_loadu_ps(x_ptr.add(l + 32));
                    acc1 = _mm256_fmadd_ps(q_lo, x1, acc1);
                    acc2 = _mm256_fmadd_ps(q_hi, x2, acc2);
                    sx1 = _mm256_add_ps(sx1, x1);
                    sx2 = _mm256_add_ps(sx2, x2);
                }

                total_acc = _mm256_fmadd_ps(acc1, _mm256_set1_ps(d1), total_acc);
                total_acc = _mm256_fnmadd_ps(sx1, _mm256_set1_ps(min1), total_acc);
                total_acc = _mm256_fmadd_ps(acc2, _mm256_set1_ps(d2), total_acc);
                total_acc = _mm256_fnmadd_ps(sx2, _mm256_set1_ps(min2), total_acc);
            }
        }
        hsum256_ps(total_acc)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot_q6_k(src: &[u8], x: &[f32]) -> f32 {
        let mask_low4 = _mm256_set1_epi32(0x0F);
        let mask_2bit = _mm256_set1_epi32(0x03);
        let c32 = _mm256_set1_epi32(32);
        let mut total_acc = _mm256_setzero_ps();

        for (block, x_blk) in src.chunks_exact(210).zip(x.chunks_exact(256)) {
            let ql_all = &block[0..128];
            let qh_all = &block[128..192];
            let sc_all = &block[192..208];
            let d = f16_le(&block[208..210]);
            let mut blk_acc = _mm256_setzero_ps();

            for half_idx in 0..2 {
                let ql = &ql_all[half_idx * 64..];
                let qh = &qh_all[half_idx * 32..];
                let sc = &sc_all[half_idx * 8..];
                let xh = &x_blk[half_idx * 128..];

                for is in 0..2 {
                    let l_base = is * 16;
                    let mut a0 = _mm256_setzero_ps();
                    let mut a1 = _mm256_setzero_ps();
                    let mut a2 = _mm256_setzero_ps();
                    let mut a3 = _mm256_setzero_ps();

                    for k8 in 0..2 {
                        let l = l_base + k8 * 8;
                        let ql0 =
                            _mm256_cvtepu8_epi32(_mm_loadl_epi64(ql.as_ptr().add(l) as *const __m128i));
                        let ql32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                            ql.as_ptr().add(l + 32) as *const __m128i,
                        ));
                        let qhv =
                            _mm256_cvtepu8_epi32(_mm_loadl_epi64(qh.as_ptr().add(l) as *const __m128i));

                        let q1 = _mm256_sub_epi32(
                            _mm256_or_si256(
                                _mm256_and_si256(ql0, mask_low4),
                                _mm256_slli_epi32::<4>(_mm256_and_si256(qhv, mask_2bit)),
                            ),
                            c32,
                        );
                        let q2 = _mm256_sub_epi32(
                            _mm256_or_si256(
                                _mm256_and_si256(ql32, mask_low4),
                                _mm256_slli_epi32::<4>(_mm256_and_si256(
                                    _mm256_srli_epi32::<2>(qhv),
                                    mask_2bit,
                                )),
                            ),
                            c32,
                        );
                        let q3 = _mm256_sub_epi32(
                            _mm256_or_si256(
                                _mm256_srli_epi32::<4>(ql0),
                                _mm256_slli_epi32::<4>(_mm256_and_si256(
                                    _mm256_srli_epi32::<4>(qhv),
                                    mask_2bit,
                                )),
                            ),
                            c32,
                        );
                        let q4 = _mm256_sub_epi32(
                            _mm256_or_si256(
                                _mm256_srli_epi32::<4>(ql32),
                                _mm256_slli_epi32::<4>(_mm256_and_si256(
                                    _mm256_srli_epi32::<6>(qhv),
                                    mask_2bit,
                                )),
                            ),
                            c32,
                        );

                        a0 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(q1),
                            _mm256_loadu_ps(xh.as_ptr().add(l)),
                            a0,
                        );
                        a1 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(q2),
                            _mm256_loadu_ps(xh.as_ptr().add(l + 32)),
                            a1,
                        );
                        a2 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(q3),
                            _mm256_loadu_ps(xh.as_ptr().add(l + 64)),
                            a2,
                        );
                        a3 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(q4),
                            _mm256_loadu_ps(xh.as_ptr().add(l + 96)),
                            a3,
                        );
                    }

                    blk_acc =
                        _mm256_fmadd_ps(a0, _mm256_set1_ps((sc[is] as i8) as f32), blk_acc);
                    blk_acc =
                        _mm256_fmadd_ps(a1, _mm256_set1_ps((sc[is + 2] as i8) as f32), blk_acc);
                    blk_acc =
                        _mm256_fmadd_ps(a2, _mm256_set1_ps((sc[is + 4] as i8) as f32), blk_acc);
                    blk_acc =
                        _mm256_fmadd_ps(a3, _mm256_set1_ps((sc[is + 6] as i8) as f32), blk_acc);
                }
            }
            total_acc = _mm256_fmadd_ps(blk_acc, _mm256_set1_ps(d), total_acc);
        }
        hsum256_ps(total_acc)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    unsafe fn dot_iq4_subblock32(
        qs_ptr: *const u8,
        x_ptr: *const f32,
        lut128: __m128i,
        mask0f: __m128i,
    ) -> __m256 {
        let q16 = _mm_loadu_si128(qs_ptr as *const __m128i);
        let lo_idx = _mm_and_si128(q16, mask0f);
        let hi_idx = _mm_and_si128(_mm_srli_epi16::<4>(q16), mask0f);
        let v_lo = _mm_shuffle_epi8(lut128, lo_idx);
        let v_hi = _mm_shuffle_epi8(lut128, hi_idx);

        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_lo));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v_lo)));
        let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_hi));
        let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v_hi)));

        let mut acc = _mm256_mul_ps(f0, _mm256_loadu_ps(x_ptr));
        acc = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x_ptr.add(8)), acc);
        acc = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x_ptr.add(16)), acc);
        _mm256_fmadd_ps(f3, _mm256_loadu_ps(x_ptr.add(24)), acc)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot_iq4_nl(src: &[u8], x: &[f32]) -> f32 {
        let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let mask0f = _mm_set1_epi8(0x0F);
        let mut total_acc = _mm256_setzero_ps();
        for (block, x_blk) in src.chunks_exact(18).zip(x.chunks_exact(32)) {
            let d = f16_le(&block[0..2]);
            let blk_acc = dot_iq4_subblock32(block[2..18].as_ptr(), x_blk.as_ptr(), lut128, mask0f);
            total_acc = _mm256_fmadd_ps(blk_acc, _mm256_set1_ps(d), total_acc);
        }
        hsum256_ps(total_acc)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot_iq4_xs(src: &[u8], x: &[f32]) -> f32 {
        let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let mask0f = _mm_set1_epi8(0x0F);
        let mut total_acc = _mm256_setzero_ps();
        for (block, x_blk) in src.chunks_exact(136).zip(x.chunks_exact(256)) {
            let d = f16_le(&block[0..2]);
            let scales_h = u16::from_le_bytes([block[2], block[3]]);
            let scales_l = &block[4..8];
            let qs_all = &block[8..136];
            for ib in 0..8 {
                let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                    | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                let dl = d * ((ls - 32) as f32);
                let blk_acc = dot_iq4_subblock32(
                    qs_all.as_ptr().add(ib * 16),
                    x_blk.as_ptr().add(ib * 32),
                    lut128,
                    mask0f,
                );
                total_acc = _mm256_fmadd_ps(blk_acc, _mm256_set1_ps(dl), total_acc);
            }
        }
        hsum256_ps(total_acc)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    unsafe fn iq3_octuple_fma(
        g1: u32,
        g2: u32,
        signs: u8,
        x_ptr: *const f32,
        bit_pos: __m256i,
        sign_bit: __m256i,
        blk_acc: __m256,
    ) -> __m256 {
        let grid64 = (g1 as u64) | ((g2 as u64) << 32);
        let grid8 = _mm_cvtsi64_si128(grid64 as i64);
        let grid_f32 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(grid8));
        let s_bcast = _mm256_set1_epi32(signs as i32);
        let neg_mask = _mm256_cmpeq_epi32(_mm256_and_si256(s_bcast, bit_pos), bit_pos);
        let sign_flip = _mm256_and_si256(neg_mask, sign_bit);
        let signed = _mm256_castsi256_ps(_mm256_xor_si256(_mm256_castps_si256(grid_f32), sign_flip));
        _mm256_fmadd_ps(signed, _mm256_loadu_ps(x_ptr), blk_acc)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot_iq3_xxs(src: &[u8], x: &[f32]) -> f32 {
        let bit_pos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        let sign_bit = _mm256_set1_epi32(i32::MIN);
        let mut total_acc = _mm256_setzero_ps();

        for (block, x_blk) in src.chunks_exact(98).zip(x.chunks_exact(256)) {
            let d = f16_le(&block[0..2]);
            let qs_all = &block[2..66];
            let scales_and_signs = &block[66..98];
            for ib32 in 0..8 {
                let s = &scales_and_signs[ib32 * 4..ib32 * 4 + 4];
                let aux32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
                let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
                let mut blk_acc = _mm256_setzero_ps();
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                    let g1 = IQ3XXS_GRID[qs[2 * l] as usize];
                    let g2 = IQ3XXS_GRID[qs[2 * l + 1] as usize];
                    blk_acc = iq3_octuple_fma(
                        g1,
                        g2,
                        signs,
                        x_blk.as_ptr().add(ib32 * 32 + l * 8),
                        bit_pos,
                        sign_bit,
                        blk_acc,
                    );
                }
                total_acc = _mm256_fmadd_ps(blk_acc, _mm256_set1_ps(db), total_acc);
            }
        }
        hsum256_ps(total_acc)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot_iq3_s(src: &[u8], x: &[f32]) -> f32 {
        let bit_pos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        let sign_bit = _mm256_set1_epi32(i32::MIN);
        let mut total_acc = _mm256_setzero_ps();

        for (block, x_blk) in src.chunks_exact(110).zip(x.chunks_exact(256)) {
            let d = f16_le(&block[0..2]);
            let qs_all = &block[2..66];
            let qh_all = &block[66..74];
            let signs_all = &block[74..106];
            let scales = &block[106..110];
            for pair in 0..4 {
                let db1 = d * ((1 + 2 * ((scales[pair] & 0x0F) as i32)) as f32);
                let db2 = d * ((1 + 2 * ((scales[pair] >> 4) as i32)) as f32);

                let qs1 = &qs_all[pair * 16..pair * 16 + 8];
                let qh0 = qh_all[pair * 2] as usize;
                let signs1 = &signs_all[pair * 8..pair * 8 + 4];
                let mut blk_acc1 = _mm256_setzero_ps();
                for l in 0..4 {
                    let idx1 = (qs1[2 * l] as usize) | ((qh0 << (8 - 2 * l)) & 256);
                    let idx2 = (qs1[2 * l + 1] as usize) | ((qh0 << (7 - 2 * l)) & 256);
                    blk_acc1 = iq3_octuple_fma(
                        IQ3S_GRID[idx1],
                        IQ3S_GRID[idx2],
                        signs1[l],
                        x_blk.as_ptr().add(pair * 64 + l * 8),
                        bit_pos,
                        sign_bit,
                        blk_acc1,
                    );
                }
                total_acc = _mm256_fmadd_ps(blk_acc1, _mm256_set1_ps(db1), total_acc);

                let qs2 = &qs_all[pair * 16 + 8..pair * 16 + 16];
                let qh1 = qh_all[pair * 2 + 1] as usize;
                let signs2 = &signs_all[pair * 8 + 4..pair * 8 + 8];
                let mut blk_acc2 = _mm256_setzero_ps();
                for l in 0..4 {
                    let idx1 = (qs2[2 * l] as usize) | ((qh1 << (8 - 2 * l)) & 256);
                    let idx2 = (qs2[2 * l + 1] as usize) | ((qh1 << (7 - 2 * l)) & 256);
                    blk_acc2 = iq3_octuple_fma(
                        IQ3S_GRID[idx1],
                        IQ3S_GRID[idx2],
                        signs2[l],
                        x_blk.as_ptr().add(pair * 64 + 32 + l * 8),
                        bit_pos,
                        sign_bit,
                        blk_acc2,
                    );
                }
                total_acc = _mm256_fmadd_ps(blk_acc2, _mm256_set1_ps(db2), total_acc);
            }
        }
        hsum256_ps(total_acc)
    }
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot2_f32(src: &[u8], x0: &[f32], x1: &[f32]) -> (f32, f32) {
        let chunks = x0.len() / 8;
        let src_ptr = src.as_ptr() as *const f32;
        let x0_ptr = x0.as_ptr();
        let x1_ptr = x1.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for i in 0..chunks {
            let va = _mm256_loadu_ps(src_ptr.add(i * 8));
            acc0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(x0_ptr.add(i * 8)), acc0);
            acc1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(x1_ptr.add(i * 8)), acc1);
        }
        let mut s0 = hsum256_ps(acc0);
        let mut s1 = hsum256_ps(acc1);
        for i in chunks * 8..x0.len() {
            let b = &src[i * 4..i * 4 + 4];
            let w = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            s0 += w * x0[i];
            s1 += w * x1[i];
        }
        (s0, s1)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot2_q8_0(src: &[u8], x0: &[f32], x1: &[f32]) -> (f32, f32) {
        let mut total0 = _mm256_setzero_ps();
        let mut total1 = _mm256_setzero_ps();
        for ((block, x0_blk), x1_blk) in src
            .chunks_exact(34)
            .zip(x0.chunks_exact(32))
            .zip(x1.chunks_exact(32))
        {
            let vd = _mm256_set1_ps(f16_le(&block[0..2]));
            let q_ptr = block[2..34].as_ptr();
            let x0_ptr = x0_blk.as_ptr();
            let x1_ptr = x1_blk.as_ptr();
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            for k in 0..4 {
                let q8 = _mm_loadl_epi64(q_ptr.add(k * 8) as *const __m128i);
                let qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
                acc0 = _mm256_fmadd_ps(qf, _mm256_loadu_ps(x0_ptr.add(k * 8)), acc0);
                acc1 = _mm256_fmadd_ps(qf, _mm256_loadu_ps(x1_ptr.add(k * 8)), acc1);
            }
            total0 = _mm256_fmadd_ps(acc0, vd, total0);
            total1 = _mm256_fmadd_ps(acc1, vd, total1);
        }
        (hsum256_ps(total0), hsum256_ps(total1))
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot2_q4_k(src: &[u8], x0: &[f32], x1: &[f32]) -> (f32, f32) {
        let mask_low4 = _mm256_set1_epi32(0x0F);
        let mut total0 = _mm256_setzero_ps();
        let mut total1 = _mm256_setzero_ps();
        for ((block, x0_blk), x1_blk) in src
            .chunks_exact(144)
            .zip(x0.chunks_exact(256))
            .zip(x1.chunks_exact(256))
        {
            let d = f16_le(&block[0..2]);
            let dmin = f16_le(&block[2..4]);
            let scales = &block[4..16];
            let qs = &block[16..144];
            for j_blk in 0..4 {
                let is = j_blk * 2;
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let vd1 = _mm256_set1_ps(d * (sc1 as f32));
                let vmin1 = _mm256_set1_ps(dmin * (m1 as f32));
                let vd2 = _mm256_set1_ps(d * (sc2 as f32));
                let vmin2 = _mm256_set1_ps(dmin * (m2 as f32));

                let q_ptr = qs[j_blk * 32..].as_ptr();
                let x0_ptr = x0_blk[j_blk * 64..].as_ptr();
                let x1_ptr = x1_blk[j_blk * 64..].as_ptr();
                let mut acc1_0 = _mm256_setzero_ps();
                let mut acc2_0 = _mm256_setzero_ps();
                let mut sx1_0 = _mm256_setzero_ps();
                let mut sx2_0 = _mm256_setzero_ps();
                let mut acc1_1 = _mm256_setzero_ps();
                let mut acc2_1 = _mm256_setzero_ps();
                let mut sx1_1 = _mm256_setzero_ps();
                let mut sx2_1 = _mm256_setzero_ps();

                for k8 in 0..4 {
                    let l = k8 * 8;
                    let qv = _mm256_cvtepu8_epi32(_mm_loadl_epi64(q_ptr.add(l) as *const __m128i));
                    let q_lo = _mm256_cvtepi32_ps(_mm256_and_si256(qv, mask_low4));
                    let q_hi = _mm256_cvtepi32_ps(_mm256_srli_epi32::<4>(qv));

                    let v0_1 = _mm256_loadu_ps(x0_ptr.add(l));
                    let v0_2 = _mm256_loadu_ps(x0_ptr.add(l + 32));
                    acc1_0 = _mm256_fmadd_ps(q_lo, v0_1, acc1_0);
                    acc2_0 = _mm256_fmadd_ps(q_hi, v0_2, acc2_0);
                    sx1_0 = _mm256_add_ps(sx1_0, v0_1);
                    sx2_0 = _mm256_add_ps(sx2_0, v0_2);

                    let v1_1 = _mm256_loadu_ps(x1_ptr.add(l));
                    let v1_2 = _mm256_loadu_ps(x1_ptr.add(l + 32));
                    acc1_1 = _mm256_fmadd_ps(q_lo, v1_1, acc1_1);
                    acc2_1 = _mm256_fmadd_ps(q_hi, v1_2, acc2_1);
                    sx1_1 = _mm256_add_ps(sx1_1, v1_1);
                    sx2_1 = _mm256_add_ps(sx2_1, v1_2);
                }

                total0 = _mm256_fmadd_ps(acc1_0, vd1, total0);
                total0 = _mm256_fnmadd_ps(sx1_0, vmin1, total0);
                total0 = _mm256_fmadd_ps(acc2_0, vd2, total0);
                total0 = _mm256_fnmadd_ps(sx2_0, vmin2, total0);

                total1 = _mm256_fmadd_ps(acc1_1, vd1, total1);
                total1 = _mm256_fnmadd_ps(sx1_1, vmin1, total1);
                total1 = _mm256_fmadd_ps(acc2_1, vd2, total1);
                total1 = _mm256_fnmadd_ps(sx2_1, vmin2, total1);
            }
        }
        (hsum256_ps(total0), hsum256_ps(total1))
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot2_q6_k(src: &[u8], x0: &[f32], x1: &[f32]) -> (f32, f32) {
        let mask_low4 = _mm256_set1_epi32(0x0F);
        let mask_2bit = _mm256_set1_epi32(0x03);
        let c32 = _mm256_set1_epi32(32);
        let mut total0 = _mm256_setzero_ps();
        let mut total1 = _mm256_setzero_ps();

        for ((block, x0_blk), x1_blk) in src
            .chunks_exact(210)
            .zip(x0.chunks_exact(256))
            .zip(x1.chunks_exact(256))
        {
            let ql_all = &block[0..128];
            let qh_all = &block[128..192];
            let sc_all = &block[192..208];
            let vd = _mm256_set1_ps(f16_le(&block[208..210]));
            let mut blk0 = _mm256_setzero_ps();
            let mut blk1 = _mm256_setzero_ps();

            for half_idx in 0..2 {
                let ql = &ql_all[half_idx * 64..];
                let qh = &qh_all[half_idx * 32..];
                let sc = &sc_all[half_idx * 8..];
                let x0h = &x0_blk[half_idx * 128..];
                let x1h = &x1_blk[half_idx * 128..];

                for is in 0..2 {
                    let l_base = is * 16;
                    let mut a0_0 = _mm256_setzero_ps();
                    let mut a1_0 = _mm256_setzero_ps();
                    let mut a2_0 = _mm256_setzero_ps();
                    let mut a3_0 = _mm256_setzero_ps();
                    let mut a0_1 = _mm256_setzero_ps();
                    let mut a1_1 = _mm256_setzero_ps();
                    let mut a2_1 = _mm256_setzero_ps();
                    let mut a3_1 = _mm256_setzero_ps();

                    for k8 in 0..2 {
                        let l = l_base + k8 * 8;
                        let ql0 =
                            _mm256_cvtepu8_epi32(_mm_loadl_epi64(ql.as_ptr().add(l) as *const __m128i));
                        let ql32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                            ql.as_ptr().add(l + 32) as *const __m128i,
                        ));
                        let qhv =
                            _mm256_cvtepu8_epi32(_mm_loadl_epi64(qh.as_ptr().add(l) as *const __m128i));

                        let q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                            _mm256_or_si256(
                                _mm256_and_si256(ql0, mask_low4),
                                _mm256_slli_epi32::<4>(_mm256_and_si256(qhv, mask_2bit)),
                            ),
                            c32,
                        ));
                        let q2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                            _mm256_or_si256(
                                _mm256_and_si256(ql32, mask_low4),
                                _mm256_slli_epi32::<4>(_mm256_and_si256(
                                    _mm256_srli_epi32::<2>(qhv),
                                    mask_2bit,
                                )),
                            ),
                            c32,
                        ));
                        let q3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                            _mm256_or_si256(
                                _mm256_srli_epi32::<4>(ql0),
                                _mm256_slli_epi32::<4>(_mm256_and_si256(
                                    _mm256_srli_epi32::<4>(qhv),
                                    mask_2bit,
                                )),
                            ),
                            c32,
                        ));
                        let q4 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                            _mm256_or_si256(
                                _mm256_srli_epi32::<4>(ql32),
                                _mm256_slli_epi32::<4>(_mm256_and_si256(
                                    _mm256_srli_epi32::<6>(qhv),
                                    mask_2bit,
                                )),
                            ),
                            c32,
                        ));

                        a0_0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(x0h.as_ptr().add(l)), a0_0);
                        a1_0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(x0h.as_ptr().add(l + 32)), a1_0);
                        a2_0 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(x0h.as_ptr().add(l + 64)), a2_0);
                        a3_0 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(x0h.as_ptr().add(l + 96)), a3_0);

                        a0_1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(x1h.as_ptr().add(l)), a0_1);
                        a1_1 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(x1h.as_ptr().add(l + 32)), a1_1);
                        a2_1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(x1h.as_ptr().add(l + 64)), a2_1);
                        a3_1 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(x1h.as_ptr().add(l + 96)), a3_1);
                    }

                    let s0 = _mm256_set1_ps((sc[is] as i8) as f32);
                    let s1 = _mm256_set1_ps((sc[is + 2] as i8) as f32);
                    let s2 = _mm256_set1_ps((sc[is + 4] as i8) as f32);
                    let s3 = _mm256_set1_ps((sc[is + 6] as i8) as f32);
                    blk0 = _mm256_fmadd_ps(a0_0, s0, blk0);
                    blk0 = _mm256_fmadd_ps(a1_0, s1, blk0);
                    blk0 = _mm256_fmadd_ps(a2_0, s2, blk0);
                    blk0 = _mm256_fmadd_ps(a3_0, s3, blk0);

                    blk1 = _mm256_fmadd_ps(a0_1, s0, blk1);
                    blk1 = _mm256_fmadd_ps(a1_1, s1, blk1);
                    blk1 = _mm256_fmadd_ps(a2_1, s2, blk1);
                    blk1 = _mm256_fmadd_ps(a3_1, s3, blk1);
                }
            }
            total0 = _mm256_fmadd_ps(blk0, vd, total0);
            total1 = _mm256_fmadd_ps(blk1, vd, total1);
        }
        (hsum256_ps(total0), hsum256_ps(total1))
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    unsafe fn dot2_iq4_subblock32(
        qs_ptr: *const u8,
        x0_ptr: *const f32,
        x1_ptr: *const f32,
        lut128: __m128i,
        mask0f: __m128i,
    ) -> (__m256, __m256) {
        let q16 = _mm_loadu_si128(qs_ptr as *const __m128i);
        let lo_idx = _mm_and_si128(q16, mask0f);
        let hi_idx = _mm_and_si128(_mm_srli_epi16::<4>(q16), mask0f);
        let v_lo = _mm_shuffle_epi8(lut128, lo_idx);
        let v_hi = _mm_shuffle_epi8(lut128, hi_idx);

        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_lo));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v_lo)));
        let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_hi));
        let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v_hi)));

        let mut acc0 = _mm256_mul_ps(f0, _mm256_loadu_ps(x0_ptr));
        acc0 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0_ptr.add(8)), acc0);
        acc0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x0_ptr.add(16)), acc0);
        acc0 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x0_ptr.add(24)), acc0);

        let mut acc1 = _mm256_mul_ps(f0, _mm256_loadu_ps(x1_ptr));
        acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x1_ptr.add(8)), acc1);
        acc1 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x1_ptr.add(16)), acc1);
        acc1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x1_ptr.add(24)), acc1);
        (acc0, acc1)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot2_iq4_nl(src: &[u8], x0: &[f32], x1: &[f32]) -> (f32, f32) {
        let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let mask0f = _mm_set1_epi8(0x0F);
        let mut total0 = _mm256_setzero_ps();
        let mut total1 = _mm256_setzero_ps();
        for ((block, x0_blk), x1_blk) in src
            .chunks_exact(18)
            .zip(x0.chunks_exact(32))
            .zip(x1.chunks_exact(32))
        {
            let vd = _mm256_set1_ps(f16_le(&block[0..2]));
            let (b0, b1) = dot2_iq4_subblock32(
                block[2..18].as_ptr(),
                x0_blk.as_ptr(),
                x1_blk.as_ptr(),
                lut128,
                mask0f,
            );
            total0 = _mm256_fmadd_ps(b0, vd, total0);
            total1 = _mm256_fmadd_ps(b1, vd, total1);
        }
        (hsum256_ps(total0), hsum256_ps(total1))
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot2_iq4_xs(src: &[u8], x0: &[f32], x1: &[f32]) -> (f32, f32) {
        let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let mask0f = _mm_set1_epi8(0x0F);
        let mut total0 = _mm256_setzero_ps();
        let mut total1 = _mm256_setzero_ps();
        for ((block, x0_blk), x1_blk) in src
            .chunks_exact(136)
            .zip(x0.chunks_exact(256))
            .zip(x1.chunks_exact(256))
        {
            let d = f16_le(&block[0..2]);
            let scales_h = u16::from_le_bytes([block[2], block[3]]);
            let scales_l = &block[4..8];
            let qs_all = &block[8..136];
            for ib in 0..8 {
                let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                    | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                let vdl = _mm256_set1_ps(d * ((ls - 32) as f32));
                let (b0, b1) = dot2_iq4_subblock32(
                    qs_all.as_ptr().add(ib * 16),
                    x0_blk.as_ptr().add(ib * 32),
                    x1_blk.as_ptr().add(ib * 32),
                    lut128,
                    mask0f,
                );
                total0 = _mm256_fmadd_ps(b0, vdl, total0);
                total1 = _mm256_fmadd_ps(b1, vdl, total1);
            }
        }
        (hsum256_ps(total0), hsum256_ps(total1))
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    unsafe fn iq3_octuple_signed(
        g1: u32,
        g2: u32,
        signs: u8,
        bit_pos: __m256i,
        sign_bit: __m256i,
    ) -> __m256 {
        let grid64 = (g1 as u64) | ((g2 as u64) << 32);
        let grid8 = _mm_cvtsi64_si128(grid64 as i64);
        let grid_f32 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(grid8));
        let s_bcast = _mm256_set1_epi32(signs as i32);
        let neg_mask = _mm256_cmpeq_epi32(_mm256_and_si256(s_bcast, bit_pos), bit_pos);
        let sign_flip = _mm256_and_si256(neg_mask, sign_bit);
        _mm256_castsi256_ps(_mm256_xor_si256(_mm256_castps_si256(grid_f32), sign_flip))
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot2_iq3_xxs(src: &[u8], x0: &[f32], x1: &[f32]) -> (f32, f32) {
        let bit_pos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        let sign_bit = _mm256_set1_epi32(i32::MIN);
        let mut total0 = _mm256_setzero_ps();
        let mut total1 = _mm256_setzero_ps();

        for ((block, x0_blk), x1_blk) in src
            .chunks_exact(98)
            .zip(x0.chunks_exact(256))
            .zip(x1.chunks_exact(256))
        {
            let d = f16_le(&block[0..2]);
            let qs_all = &block[2..66];
            let scales_and_signs = &block[66..98];
            for ib32 in 0..8 {
                let s = &scales_and_signs[ib32 * 4..ib32 * 4 + 4];
                let aux32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                let vdb = _mm256_set1_ps(d * (0.5 + ((aux32 >> 28) as f32)) * 0.5);
                let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
                let mut blk0 = _mm256_setzero_ps();
                let mut blk1 = _mm256_setzero_ps();
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                    let g1 = IQ3XXS_GRID[qs[2 * l] as usize];
                    let g2 = IQ3XXS_GRID[qs[2 * l + 1] as usize];
                    let signed = iq3_octuple_signed(g1, g2, signs, bit_pos, sign_bit);
                    let off = ib32 * 32 + l * 8;
                    blk0 = _mm256_fmadd_ps(signed, _mm256_loadu_ps(x0_blk.as_ptr().add(off)), blk0);
                    blk1 = _mm256_fmadd_ps(signed, _mm256_loadu_ps(x1_blk.as_ptr().add(off)), blk1);
                }
                total0 = _mm256_fmadd_ps(blk0, vdb, total0);
                total1 = _mm256_fmadd_ps(blk1, vdb, total1);
            }
        }
        (hsum256_ps(total0), hsum256_ps(total1))
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot2_iq3_s(src: &[u8], x0: &[f32], x1: &[f32]) -> (f32, f32) {
        let bit_pos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        let sign_bit = _mm256_set1_epi32(i32::MIN);
        let mut total0 = _mm256_setzero_ps();
        let mut total1 = _mm256_setzero_ps();

        for ((block, x0_blk), x1_blk) in src
            .chunks_exact(110)
            .zip(x0.chunks_exact(256))
            .zip(x1.chunks_exact(256))
        {
            let d = f16_le(&block[0..2]);
            let qs_all = &block[2..66];
            let qh_all = &block[66..74];
            let signs_all = &block[74..106];
            let scales = &block[106..110];
            for pair in 0..4 {
                let vdb1 = _mm256_set1_ps(d * ((1 + 2 * ((scales[pair] & 0x0F) as i32)) as f32));
                let vdb2 = _mm256_set1_ps(d * ((1 + 2 * ((scales[pair] >> 4) as i32)) as f32));

                let qs1 = &qs_all[pair * 16..pair * 16 + 8];
                let qh0 = qh_all[pair * 2] as usize;
                let signs1 = &signs_all[pair * 8..pair * 8 + 4];
                let mut blk1_0 = _mm256_setzero_ps();
                let mut blk1_1 = _mm256_setzero_ps();
                for l in 0..4 {
                    let idx1 = (qs1[2 * l] as usize) | ((qh0 << (8 - 2 * l)) & 256);
                    let idx2 = (qs1[2 * l + 1] as usize) | ((qh0 << (7 - 2 * l)) & 256);
                    let signed = iq3_octuple_signed(
                        IQ3S_GRID[idx1],
                        IQ3S_GRID[idx2],
                        signs1[l],
                        bit_pos,
                        sign_bit,
                    );
                    let off = pair * 64 + l * 8;
                    blk1_0 = _mm256_fmadd_ps(signed, _mm256_loadu_ps(x0_blk.as_ptr().add(off)), blk1_0);
                    blk1_1 = _mm256_fmadd_ps(signed, _mm256_loadu_ps(x1_blk.as_ptr().add(off)), blk1_1);
                }
                total0 = _mm256_fmadd_ps(blk1_0, vdb1, total0);
                total1 = _mm256_fmadd_ps(blk1_1, vdb1, total1);

                let qs2 = &qs_all[pair * 16 + 8..pair * 16 + 16];
                let qh1 = qh_all[pair * 2 + 1] as usize;
                let signs2 = &signs_all[pair * 8 + 4..pair * 8 + 8];
                let mut blk2_0 = _mm256_setzero_ps();
                let mut blk2_1 = _mm256_setzero_ps();
                for l in 0..4 {
                    let idx1 = (qs2[2 * l] as usize) | ((qh1 << (8 - 2 * l)) & 256);
                    let idx2 = (qs2[2 * l + 1] as usize) | ((qh1 << (7 - 2 * l)) & 256);
                    let signed = iq3_octuple_signed(
                        IQ3S_GRID[idx1],
                        IQ3S_GRID[idx2],
                        signs2[l],
                        bit_pos,
                        sign_bit,
                    );
                    let off = pair * 64 + 32 + l * 8;
                    blk2_0 = _mm256_fmadd_ps(signed, _mm256_loadu_ps(x0_blk.as_ptr().add(off)), blk2_0);
                    blk2_1 = _mm256_fmadd_ps(signed, _mm256_loadu_ps(x1_blk.as_ptr().add(off)), blk2_1);
                }
                total0 = _mm256_fmadd_ps(blk2_0, vdb2, total0);
                total1 = _mm256_fmadd_ps(blk2_1, vdb2, total1);
            }
        }
        (hsum256_ps(total0), hsum256_ps(total1))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn iq3_signs_to_mul(
        signs_u32: u32,
        shuf: __m256i,
        bit_mask: __m256i,
        ones_i8: __m256i,
    ) -> __m256i {
        let s_bcast = _mm256_set1_epi32(signs_u32 as i32);
        let s_lanes = _mm256_shuffle_epi8(s_bcast, shuf);
        let masked = _mm256_and_si256(s_lanes, bit_mask);
        let is_neg = _mm256_cmpeq_epi8(masked, bit_mask);
        _mm256_or_si256(is_neg, ones_i8)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn iq3_s_grid_32(qs: &[u8], qh: usize) -> __m256i {
        let grid_u32: [u32; 8] = [
            IQ3S_GRID[(qs[0] as usize) | ((qh << 8) & 256)],
            IQ3S_GRID[(qs[1] as usize) | ((qh << 7) & 256)],
            IQ3S_GRID[(qs[2] as usize) | ((qh << 6) & 256)],
            IQ3S_GRID[(qs[3] as usize) | ((qh << 5) & 256)],
            IQ3S_GRID[(qs[4] as usize) | ((qh << 4) & 256)],
            IQ3S_GRID[(qs[5] as usize) | ((qh << 3) & 256)],
            IQ3S_GRID[(qs[6] as usize) | ((qh << 2) & 256)],
            IQ3S_GRID[(qs[7] as usize) | ((qh << 1) & 256)],
        ];
        _mm256_loadu_si256(grid_u32.as_ptr() as *const __m256i)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot_iq3_xxs_q8k(src: &[u8], q8k: &[BlockQ8K]) -> f32 {
        let shuf = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let bit_mask = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
        let ones_i8 = _mm256_set1_epi8(1);
        let mut total_acc = _mm256_setzero_ps();

        for (block, qb) in src.chunks_exact(98).zip(q8k.iter()) {
            _mm_prefetch((block.as_ptr() as *const i8).wrapping_add(2048), _MM_HINT_T0);
            let d = f16_le(&block[0..2]) * qb.d * 0.25;
            let qs_all = &block[2..66];
            let scales_and_signs = &block[66..98];
            let mut sum_i32 = _mm256_setzero_si256();

            for ib32 in 0..8 {
                let s = &scales_and_signs[ib32 * 4..ib32 * 4 + 4];
                let aux32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                let ls = ((aux32 >> 28) * 2 + 1) as i16;
                let vls = _mm256_set1_epi16(ls);

                let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
                let grid_u32: [u32; 8] = [
                    IQ3XXS_GRID[qs[0] as usize],
                    IQ3XXS_GRID[qs[1] as usize],
                    IQ3XXS_GRID[qs[2] as usize],
                    IQ3XXS_GRID[qs[3] as usize],
                    IQ3XXS_GRID[qs[4] as usize],
                    IQ3XXS_GRID[qs[5] as usize],
                    IQ3XXS_GRID[qs[6] as usize],
                    IQ3XXS_GRID[qs[7] as usize],
                ];
                let grid_u8 = _mm256_loadu_si256(grid_u32.as_ptr() as *const __m256i);

                let s0 = KSIGNS_IQ2XS[(aux32 & 127) as usize] as u32;
                let s1 = KSIGNS_IQ2XS[((aux32 >> 7) & 127) as usize] as u32;
                let s2 = KSIGNS_IQ2XS[((aux32 >> 14) & 127) as usize] as u32;
                let s3 = KSIGNS_IQ2XS[((aux32 >> 21) & 127) as usize] as u32;
                let signs_u32 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                let sign_mul = iq3_signs_to_mul(signs_u32, shuf, bit_mask, ones_i8);

                let q8_vec =
                    _mm256_loadu_si256(qb.qs.as_ptr().add(ib32 * 32) as *const __m256i);
                let q8_signed = _mm256_sign_epi8(q8_vec, sign_mul);
                let p16 = _mm256_maddubs_epi16(grid_u8, q8_signed);
                let p32 = _mm256_madd_epi16(p16, vls);
                sum_i32 = _mm256_add_epi32(sum_i32, p32);
            }

            let sum_f32 = _mm256_cvtepi32_ps(sum_i32);
            total_acc = _mm256_fmadd_ps(sum_f32, _mm256_set1_ps(d), total_acc);
        }
        hsum256_ps(total_acc)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot_iq3_s_q8k(src: &[u8], q8k: &[BlockQ8K]) -> f32 {
        let shuf = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let bit_mask = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
        let ones_i8 = _mm256_set1_epi8(1);
        let mut total_acc = _mm256_setzero_ps();

        for (block, qb) in src.chunks_exact(110).zip(q8k.iter()) {
            _mm_prefetch((block.as_ptr() as *const i8).wrapping_add(2048), _MM_HINT_T0);
            let d = f16_le(&block[0..2]) * qb.d;
            let qs_all = &block[2..66];
            let qh_all = &block[66..74];
            let signs_all = &block[74..106];
            let scales = &block[106..110];
            let mut sum_i32 = _mm256_setzero_si256();

            for pair in 0..4 {
                let ls1 = (1 + 2 * ((scales[pair] & 0x0F) as i32)) as i16;
                let ls2 = (1 + 2 * ((scales[pair] >> 4) as i32)) as i16;

                let grid1 = iq3_s_grid_32(&qs_all[pair * 16..pair * 16 + 8], qh_all[pair * 2] as usize);
                let s1 = &signs_all[pair * 8..pair * 8 + 4];
                let signs1_u32 = u32::from_le_bytes([s1[0], s1[1], s1[2], s1[3]]);
                let sign_mul1 = iq3_signs_to_mul(signs1_u32, shuf, bit_mask, ones_i8);
                let q8_1 = _mm256_loadu_si256(qb.qs.as_ptr().add(pair * 64) as *const __m256i);
                let q8_1_s = _mm256_sign_epi8(q8_1, sign_mul1);
                let p16_1 = _mm256_maddubs_epi16(grid1, q8_1_s);
                let p32_1 = _mm256_madd_epi16(p16_1, _mm256_set1_epi16(ls1));

                let grid2 = iq3_s_grid_32(
                    &qs_all[pair * 16 + 8..pair * 16 + 16],
                    qh_all[pair * 2 + 1] as usize,
                );
                let s2 = &signs_all[pair * 8 + 4..pair * 8 + 8];
                let signs2_u32 = u32::from_le_bytes([s2[0], s2[1], s2[2], s2[3]]);
                let sign_mul2 = iq3_signs_to_mul(signs2_u32, shuf, bit_mask, ones_i8);
                let q8_2 =
                    _mm256_loadu_si256(qb.qs.as_ptr().add(pair * 64 + 32) as *const __m256i);
                let q8_2_s = _mm256_sign_epi8(q8_2, sign_mul2);
                let p16_2 = _mm256_maddubs_epi16(grid2, q8_2_s);
                let p32_2 = _mm256_madd_epi16(p16_2, _mm256_set1_epi16(ls2));

                sum_i32 = _mm256_add_epi32(sum_i32, _mm256_add_epi32(p32_1, p32_2));
            }

            let sum_f32 = _mm256_cvtepi32_ps(sum_i32);
            total_acc = _mm256_fmadd_ps(sum_f32, _mm256_set1_ps(d), total_acc);
        }
        hsum256_ps(total_acc)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot2_iq3_xxs_q8k(
        src: &[u8],
        q8k_0: &[BlockQ8K],
        q8k_1: &[BlockQ8K],
    ) -> (f32, f32) {
        let shuf = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let bit_mask = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
        let ones_i8 = _mm256_set1_epi8(1);
        let mut total0 = _mm256_setzero_ps();
        let mut total1 = _mm256_setzero_ps();

        for (block, (qb0, qb1)) in src.chunks_exact(98).zip(q8k_0.iter().zip(q8k_1.iter())) {
            _mm_prefetch((block.as_ptr() as *const i8).wrapping_add(2048), _MM_HINT_T0);
            let base_d = f16_le(&block[0..2]) * 0.25;
            let d0 = base_d * qb0.d;
            let d1 = base_d * qb1.d;
            let qs_all = &block[2..66];
            let scales_and_signs = &block[66..98];
            let mut sum0_i32 = _mm256_setzero_si256();
            let mut sum1_i32 = _mm256_setzero_si256();

            for ib32 in 0..8 {
                let s = &scales_and_signs[ib32 * 4..ib32 * 4 + 4];
                let aux32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                let ls = ((aux32 >> 28) * 2 + 1) as i16;
                let vls = _mm256_set1_epi16(ls);

                let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
                let grid_u32: [u32; 8] = [
                    IQ3XXS_GRID[qs[0] as usize],
                    IQ3XXS_GRID[qs[1] as usize],
                    IQ3XXS_GRID[qs[2] as usize],
                    IQ3XXS_GRID[qs[3] as usize],
                    IQ3XXS_GRID[qs[4] as usize],
                    IQ3XXS_GRID[qs[5] as usize],
                    IQ3XXS_GRID[qs[6] as usize],
                    IQ3XXS_GRID[qs[7] as usize],
                ];
                let grid_u8 = _mm256_loadu_si256(grid_u32.as_ptr() as *const __m256i);

                let s0 = KSIGNS_IQ2XS[(aux32 & 127) as usize] as u32;
                let s1 = KSIGNS_IQ2XS[((aux32 >> 7) & 127) as usize] as u32;
                let s2 = KSIGNS_IQ2XS[((aux32 >> 14) & 127) as usize] as u32;
                let s3 = KSIGNS_IQ2XS[((aux32 >> 21) & 127) as usize] as u32;
                let signs_u32 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                let sign_mul = iq3_signs_to_mul(signs_u32, shuf, bit_mask, ones_i8);

                let off = ib32 * 32;
                let q8_0 = _mm256_loadu_si256(qb0.qs.as_ptr().add(off) as *const __m256i);
                let q8_1 = _mm256_loadu_si256(qb1.qs.as_ptr().add(off) as *const __m256i);
                let q8_0_s = _mm256_sign_epi8(q8_0, sign_mul);
                let q8_1_s = _mm256_sign_epi8(q8_1, sign_mul);

                let p16_0 = _mm256_maddubs_epi16(grid_u8, q8_0_s);
                let p16_1 = _mm256_maddubs_epi16(grid_u8, q8_1_s);
                sum0_i32 = _mm256_add_epi32(sum0_i32, _mm256_madd_epi16(p16_0, vls));
                sum1_i32 = _mm256_add_epi32(sum1_i32, _mm256_madd_epi16(p16_1, vls));
            }

            total0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum0_i32), _mm256_set1_ps(d0), total0);
            total1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum1_i32), _mm256_set1_ps(d1), total1);
        }
        (hsum256_ps(total0), hsum256_ps(total1))
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot2_iq3_s_q8k(
        src: &[u8],
        q8k_0: &[BlockQ8K],
        q8k_1: &[BlockQ8K],
    ) -> (f32, f32) {
        let shuf = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let bit_mask = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
        let ones_i8 = _mm256_set1_epi8(1);
        let mut total0 = _mm256_setzero_ps();
        let mut total1 = _mm256_setzero_ps();

        for (block, (qb0, qb1)) in src.chunks_exact(110).zip(q8k_0.iter().zip(q8k_1.iter())) {
            _mm_prefetch((block.as_ptr() as *const i8).wrapping_add(2048), _MM_HINT_T0);
            let base_d = f16_le(&block[0..2]);
            let d0 = base_d * qb0.d;
            let d1 = base_d * qb1.d;
            let qs_all = &block[2..66];
            let qh_all = &block[66..74];
            let signs_all = &block[74..106];
            let scales = &block[106..110];
            let mut sum0_i32 = _mm256_setzero_si256();
            let mut sum1_i32 = _mm256_setzero_si256();

            for pair in 0..4 {
                let vls1 = _mm256_set1_epi16((1 + 2 * ((scales[pair] & 0x0F) as i32)) as i16);
                let vls2 = _mm256_set1_epi16((1 + 2 * ((scales[pair] >> 4) as i32)) as i16);

                let grid1 =
                    iq3_s_grid_32(&qs_all[pair * 16..pair * 16 + 8], qh_all[pair * 2] as usize);
                let s1 = &signs_all[pair * 8..pair * 8 + 4];
                let signs1_u32 = u32::from_le_bytes([s1[0], s1[1], s1[2], s1[3]]);
                let sign_mul1 = iq3_signs_to_mul(signs1_u32, shuf, bit_mask, ones_i8);
                let off1 = pair * 64;
                let q8_1_0 = _mm256_loadu_si256(qb0.qs.as_ptr().add(off1) as *const __m256i);
                let q8_1_1 = _mm256_loadu_si256(qb1.qs.as_ptr().add(off1) as *const __m256i);
                let p16_1_0 = _mm256_maddubs_epi16(grid1, _mm256_sign_epi8(q8_1_0, sign_mul1));
                let p16_1_1 = _mm256_maddubs_epi16(grid1, _mm256_sign_epi8(q8_1_1, sign_mul1));

                let grid2 = iq3_s_grid_32(
                    &qs_all[pair * 16 + 8..pair * 16 + 16],
                    qh_all[pair * 2 + 1] as usize,
                );
                let s2 = &signs_all[pair * 8 + 4..pair * 8 + 8];
                let signs2_u32 = u32::from_le_bytes([s2[0], s2[1], s2[2], s2[3]]);
                let sign_mul2 = iq3_signs_to_mul(signs2_u32, shuf, bit_mask, ones_i8);
                let off2 = pair * 64 + 32;
                let q8_2_0 = _mm256_loadu_si256(qb0.qs.as_ptr().add(off2) as *const __m256i);
                let q8_2_1 = _mm256_loadu_si256(qb1.qs.as_ptr().add(off2) as *const __m256i);
                let p16_2_0 = _mm256_maddubs_epi16(grid2, _mm256_sign_epi8(q8_2_0, sign_mul2));
                let p16_2_1 = _mm256_maddubs_epi16(grid2, _mm256_sign_epi8(q8_2_1, sign_mul2));

                sum0_i32 = _mm256_add_epi32(
                    sum0_i32,
                    _mm256_add_epi32(
                        _mm256_madd_epi16(p16_1_0, vls1),
                        _mm256_madd_epi16(p16_2_0, vls2),
                    ),
                );
                sum1_i32 = _mm256_add_epi32(
                    sum1_i32,
                    _mm256_add_epi32(
                        _mm256_madd_epi16(p16_1_1, vls1),
                        _mm256_madd_epi16(p16_2_1, vls2),
                    ),
                );
            }

            total0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum0_i32), _mm256_set1_ps(d0), total0);
            total1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum1_i32), _mm256_set1_ps(d1), total1);
        }
        (hsum256_ps(total0), hsum256_ps(total1))
    }
}

fn dot_iq3_xxs_q8k_scalar(src: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mut sum = 0.0_f32;
    for (block, qb) in src.chunks_exact(98).zip(q8k.iter()) {
        let d = f16_le(&block[0..2]) * qb.d * 0.25;
        let qs_all = &block[2..66];
        let scales_and_signs = &block[66..98];
        let mut isum = 0i32;
        for ib32 in 0..8 {
            let s = &scales_and_signs[ib32 * 4..ib32 * 4 + 4];
            let aux32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            let ls = ((aux32 >> 28) * 2 + 1) as i32;
            let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
            let mut sub_sum = 0i32;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[qs[2 * l] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[qs[2 * l + 1] as usize].to_le_bytes();
                let q_off = ib32 * 32 + l * 8;
                for j in 0..4 {
                    let s1 = if (signs & KMASK_IQ2XS[j]) != 0 { -1 } else { 1 };
                    let s2 = if (signs & KMASK_IQ2XS[j + 4]) != 0 { -1 } else { 1 };
                    sub_sum += (g1[j] as i32) * s1 * (qb.qs[q_off + j] as i32);
                    sub_sum += (g2[j] as i32) * s2 * (qb.qs[q_off + 4 + j] as i32);
                }
            }
            isum += ls * sub_sum;
        }
        sum += d * (isum as f32);
    }
    sum
}

fn dot_iq3_s_q8k_scalar(src: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mut sum = 0.0_f32;
    for (block, qb) in src.chunks_exact(110).zip(q8k.iter()) {
        let d = f16_le(&block[0..2]) * qb.d;
        let qs_all = &block[2..66];
        let qh_all = &block[66..74];
        let signs_all = &block[74..106];
        let scales = &block[106..110];
        let mut isum = 0i32;
        for pair in 0..4 {
            let ls1 = 1 + 2 * ((scales[pair] & 0x0F) as i32);
            let ls2 = 1 + 2 * ((scales[pair] >> 4) as i32);

            let qs1 = &qs_all[pair * 16..pair * 16 + 8];
            let qh0 = qh_all[pair * 2] as usize;
            let signs1 = &signs_all[pair * 8..pair * 8 + 4];
            let mut sub1 = 0i32;
            for l in 0..4 {
                let idx1 = (qs1[2 * l] as usize) | ((qh0 << (8 - 2 * l)) & 256);
                let idx2 = (qs1[2 * l + 1] as usize) | ((qh0 << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[idx1].to_le_bytes();
                let g2 = IQ3S_GRID[idx2].to_le_bytes();
                let q_off = pair * 64 + l * 8;
                for j in 0..4 {
                    let s1 = if (signs1[l] & KMASK_IQ2XS[j]) != 0 { -1 } else { 1 };
                    let s2 = if (signs1[l] & KMASK_IQ2XS[j + 4]) != 0 { -1 } else { 1 };
                    sub1 += (g1[j] as i32) * s1 * (qb.qs[q_off + j] as i32);
                    sub1 += (g2[j] as i32) * s2 * (qb.qs[q_off + 4 + j] as i32);
                }
            }
            isum += ls1 * sub1;

            let qs2 = &qs_all[pair * 16 + 8..pair * 16 + 16];
            let qh1 = qh_all[pair * 2 + 1] as usize;
            let signs2 = &signs_all[pair * 8 + 4..pair * 8 + 8];
            let mut sub2 = 0i32;
            for l in 0..4 {
                let idx1 = (qs2[2 * l] as usize) | ((qh1 << (8 - 2 * l)) & 256);
                let idx2 = (qs2[2 * l + 1] as usize) | ((qh1 << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[idx1].to_le_bytes();
                let g2 = IQ3S_GRID[idx2].to_le_bytes();
                let q_off = pair * 64 + 32 + l * 8;
                for j in 0..4 {
                    let s1 = if (signs2[l] & KMASK_IQ2XS[j]) != 0 { -1 } else { 1 };
                    let s2 = if (signs2[l] & KMASK_IQ2XS[j + 4]) != 0 { -1 } else { 1 };
                    sub2 += (g1[j] as i32) * s1 * (qb.qs[q_off + j] as i32);
                    sub2 += (g2[j] as i32) * s2 * (qb.qs[q_off + 4 + j] as i32);
                }
            }
            isum += ls2 * sub2;
        }
        sum += d * (isum as f32);
    }
    sum
}

/// Runtime-dispatched AVX2+FMA integer `Q8_K` dot product for `IQ3_XXS` rows.
pub fn dot_iq3_xxs_q8k_avx2(src: &[u8], q8k: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: runtime AVX2+FMA feature check passed.
        return unsafe { avx2_kernels::dot_iq3_xxs_q8k(src, q8k) };
    }
    dot_iq3_xxs_q8k_scalar(src, q8k)
}

/// Runtime-dispatched AVX2+FMA integer `Q8_K` dot product for `IQ3_S` rows.
pub fn dot_iq3_s_q8k_avx2(src: &[u8], q8k: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: runtime AVX2+FMA feature check passed.
        return unsafe { avx2_kernels::dot_iq3_s_q8k(src, q8k) };
    }
    dot_iq3_s_q8k_scalar(src, q8k)
}

/// Runtime-dispatched 2-token AVX2+FMA integer `Q8_K` dot product for `IQ3_XXS` rows,
/// decoding each grid/sign block once across both `q8k_x0` and `q8k_x1`.
pub fn dot2_iq3_xxs_q8k_avx2(src: &[u8], q8k_x0: &[BlockQ8K], q8k_x1: &[BlockQ8K]) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: runtime AVX2+FMA feature check passed.
        return unsafe { avx2_kernels::dot2_iq3_xxs_q8k(src, q8k_x0, q8k_x1) };
    }
    (
        dot_iq3_xxs_q8k_scalar(src, q8k_x0),
        dot_iq3_xxs_q8k_scalar(src, q8k_x1),
    )
}

/// Runtime-dispatched 2-token AVX2+FMA integer `Q8_K` dot product for `IQ3_S` rows,
/// decoding each grid/sign block once across both `q8k_x0` and `q8k_x1`.
pub fn dot2_iq3_s_q8k_avx2(src: &[u8], q8k_x0: &[BlockQ8K], q8k_x1: &[BlockQ8K]) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: runtime AVX2+FMA feature check passed.
        return unsafe { avx2_kernels::dot2_iq3_s_q8k(src, q8k_x0, q8k_x1) };
    }
    (
        dot_iq3_s_q8k_scalar(src, q8k_x0),
        dot_iq3_s_q8k_scalar(src, q8k_x1),
    )
}

/// Fused single-pass quantized dot product `dot(dequant(row_bytes), x)` with
/// zero intermediate heap allocations and AVX2+FMA fast paths on x86_64.
pub fn dot_row_quantized(ggml_type: u32, row_bytes: &[u8], x: &[f32]) -> Result<f32, EngineError> {
    let expected_bytes = row_byte_size(ggml_type, x.len())?;
    if row_bytes.len() != expected_bytes {
        return Err(EngineError::InvalidShape(format!(
            "dot_row_quantized buffer len {} != expected {} bytes for {} elements (ggml_type {})",
            row_bytes.len(),
            expected_bytes,
            x.len(),
            ggml_type
        )));
    }
    if x.is_empty() {
        return Ok(0.0);
    }

    #[cfg(target_arch = "x86_64")]
    let has_avx2_fma =
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2_fma = false;

    match ggml_type {
        GGML_TYPE_F32 => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                // SAFETY: `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")` verified.
                return Ok(unsafe { avx2_kernels::dot_f32(row_bytes, x) });
            }
            let mut sum = 0.0_f32;
            for (chunk, &xv) in row_bytes.chunks_exact(4).zip(x.iter()) {
                sum += f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * xv;
            }
            Ok(sum)
        }
        GGML_TYPE_F16 => {
            let mut sum = 0.0_f32;
            for (chunk, &xv) in row_bytes.chunks_exact(2).zip(x.iter()) {
                sum += f16::from_le_bytes([chunk[0], chunk[1]]).to_f32() * xv;
            }
            Ok(sum)
        }
        GGML_TYPE_BF16 => {
            let mut sum = 0.0_f32;
            for (chunk, &xv) in row_bytes.chunks_exact(2).zip(x.iter()) {
                sum += bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32() * xv;
            }
            Ok(sum)
        }
        GGML_TYPE_Q8_0 => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                // SAFETY: runtime AVX2+FMA feature check passed.
                return Ok(unsafe { avx2_kernels::dot_q8_0(row_bytes, x) });
            }
            let mut sum = 0.0_f32;
            for (block, x_blk) in row_bytes.chunks_exact(34).zip(x.chunks_exact(QK8_0)) {
                let d = f16_le(&block[0..2]);
                let mut bsum = 0.0_f32;
                for (&q, &xv) in block[2..34].iter().zip(x_blk.iter()) {
                    bsum += ((q as i8) as f32) * xv;
                }
                sum += bsum * d;
            }
            Ok(sum)
        }
        GGML_TYPE_Q4_K => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                // SAFETY: runtime AVX2+FMA feature check passed.
                return Ok(unsafe { avx2_kernels::dot_q4_k(row_bytes, x) });
            }
            let mut sum = 0.0_f32;
            for (block, x_blk) in row_bytes.chunks_exact(144).zip(x.chunks_exact(QK_K)) {
                let d = f16_le(&block[0..2]);
                let dmin = f16_le(&block[2..4]);
                let scales = &block[4..16];
                let qs = &block[16..144];
                for j_blk in 0..4 {
                    let is = j_blk * 2;
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let q = &qs[j_blk * 32..(j_blk + 1) * 32];
                    let xb = &x_blk[j_blk * 64..(j_blk + 1) * 64];
                    for l in 0..32 {
                        sum += (d1 * ((q[l] & 0x0F) as f32) - min1) * xb[l];
                        sum += (d2 * ((q[l] >> 4) as f32) - min2) * xb[l + 32];
                    }
                }
            }
            Ok(sum)
        }
        GGML_TYPE_Q6_K => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                // SAFETY: runtime AVX2+FMA feature check passed.
                return Ok(unsafe { avx2_kernels::dot_q6_k(row_bytes, x) });
            }
            let mut sum = 0.0_f32;
            for (block, x_blk) in row_bytes.chunks_exact(210).zip(x.chunks_exact(QK_K)) {
                let ql_all = &block[0..128];
                let qh_all = &block[128..192];
                let sc_all = &block[192..208];
                let d = f16_le(&block[208..210]);
                for half_idx in 0..2 {
                    let ql = &ql_all[half_idx * 64..];
                    let qh = &qh_all[half_idx * 32..];
                    let sc = &sc_all[half_idx * 8..];
                    let xb = &x_blk[half_idx * 128..(half_idx + 1) * 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i8) - 32;
                        let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i8) - 32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8) - 32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8) - 32;
                        sum += d * ((sc[is] as i8) as f32) * (q1 as f32) * xb[l];
                        sum += d * ((sc[is + 2] as i8) as f32) * (q2 as f32) * xb[l + 32];
                        sum += d * ((sc[is + 4] as i8) as f32) * (q3 as f32) * xb[l + 64];
                        sum += d * ((sc[is + 6] as i8) as f32) * (q4 as f32) * xb[l + 96];
                    }
                }
            }
            Ok(sum)
        }
        GGML_TYPE_IQ4_NL => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                // SAFETY: runtime AVX2+FMA feature check passed.
                return Ok(unsafe { avx2_kernels::dot_iq4_nl(row_bytes, x) });
            }
            let mut sum = 0.0_f32;
            for (block, x_blk) in row_bytes.chunks_exact(18).zip(x.chunks_exact(QK4_NL)) {
                let d = f16_le(&block[0..2]);
                let qs = &block[2..18];
                let mut bsum = 0.0_f32;
                for j in 0..16 {
                    bsum += (KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32) * x_blk[j];
                    bsum += (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32) * x_blk[j + 16];
                }
                sum += bsum * d;
            }
            Ok(sum)
        }
        GGML_TYPE_IQ4_XS => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                // SAFETY: runtime AVX2+FMA feature check passed.
                return Ok(unsafe { avx2_kernels::dot_iq4_xs(row_bytes, x) });
            }
            let mut sum = 0.0_f32;
            for (block, x_blk) in row_bytes.chunks_exact(136).zip(x.chunks_exact(QK_K)) {
                let d = f16_le(&block[0..2]);
                let scales_h = u16::from_le_bytes([block[2], block[3]]);
                let scales_l = &block[4..8];
                let qs_all = &block[8..136];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                        | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * ((ls - 32) as f32);
                    let qs = &qs_all[ib * 16..(ib + 1) * 16];
                    let xb = &x_blk[ib * 32..(ib + 1) * 32];
                    let mut bsum = 0.0_f32;
                    for j in 0..16 {
                        bsum += (KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32) * xb[j];
                        bsum += (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32) * xb[j + 16];
                    }
                    sum += bsum * dl;
                }
            }
            Ok(sum)
        }
        GGML_TYPE_IQ3_XXS => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                // SAFETY: runtime AVX2+FMA feature check passed.
                return Ok(unsafe { avx2_kernels::dot_iq3_xxs(row_bytes, x) });
            }
            let mut sum = 0.0_f32;
            for (block, x_blk) in row_bytes.chunks_exact(98).zip(x.chunks_exact(QK_K)) {
                let d = f16_le(&block[0..2]);
                let qs_all = &block[2..66];
                let scales_and_signs = &block[66..98];
                for ib32 in 0..8 {
                    let s = &scales_and_signs[ib32 * 4..ib32 * 4 + 4];
                    let aux32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                    let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
                    let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
                    let mut bsum = 0.0_f32;
                    for l in 0..4 {
                        let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                        let grid1 = IQ3XXS_GRID[qs[2 * l] as usize].to_le_bytes();
                        let grid2 = IQ3XXS_GRID[qs[2 * l + 1] as usize].to_le_bytes();
                        let xb = &x_blk[ib32 * 32 + l * 8..ib32 * 32 + (l + 1) * 8];
                        for j in 0..4 {
                            let s1 = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                            let s2 = if (signs & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                            bsum += (grid1[j] as f32) * s1 * xb[j];
                            bsum += (grid2[j] as f32) * s2 * xb[j + 4];
                        }
                    }
                    sum += bsum * db;
                }
            }
            Ok(sum)
        }
        GGML_TYPE_IQ3_S => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                // SAFETY: runtime AVX2+FMA feature check passed.
                return Ok(unsafe { avx2_kernels::dot_iq3_s(row_bytes, x) });
            }
            let mut sum = 0.0_f32;
            for (block, x_blk) in row_bytes.chunks_exact(110).zip(x.chunks_exact(QK_K)) {
                let d = f16_le(&block[0..2]);
                let qs_all = &block[2..66];
                let qh_all = &block[66..74];
                let signs_all = &block[74..106];
                let scales = &block[106..110];
                for pair in 0..4 {
                    let db1 = d * ((1 + 2 * ((scales[pair] & 0x0F) as i32)) as f32);
                    let db2 = d * ((1 + 2 * ((scales[pair] >> 4) as i32)) as f32);

                    let qs1 = &qs_all[pair * 16..pair * 16 + 8];
                    let qh0 = qh_all[pair * 2] as usize;
                    let signs1 = &signs_all[pair * 8..pair * 8 + 4];
                    let xb1 = &x_blk[pair * 64..pair * 64 + 32];
                    let mut bsum1 = 0.0_f32;
                    for l in 0..4 {
                        let idx1 = (qs1[2 * l] as usize) | ((qh0 << (8 - 2 * l)) & 256);
                        let idx2 = (qs1[2 * l + 1] as usize) | ((qh0 << (7 - 2 * l)) & 256);
                        let grid1 = IQ3S_GRID[idx1].to_le_bytes();
                        let grid2 = IQ3S_GRID[idx2].to_le_bytes();
                        for j in 0..4 {
                            let s1 = if (signs1[l] & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                            let s2 = if (signs1[l] & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                            bsum1 += (grid1[j] as f32) * s1 * xb1[l * 8 + j];
                            bsum1 += (grid2[j] as f32) * s2 * xb1[l * 8 + j + 4];
                        }
                    }
                    sum += bsum1 * db1;

                    let qs2 = &qs_all[pair * 16 + 8..pair * 16 + 16];
                    let qh1 = qh_all[pair * 2 + 1] as usize;
                    let signs2 = &signs_all[pair * 8 + 4..pair * 8 + 8];
                    let xb2 = &x_blk[pair * 64 + 32..pair * 64 + 64];
                    let mut bsum2 = 0.0_f32;
                    for l in 0..4 {
                        let idx1 = (qs2[2 * l] as usize) | ((qh1 << (8 - 2 * l)) & 256);
                        let idx2 = (qs2[2 * l + 1] as usize) | ((qh1 << (7 - 2 * l)) & 256);
                        let grid1 = IQ3S_GRID[idx1].to_le_bytes();
                        let grid2 = IQ3S_GRID[idx2].to_le_bytes();
                        for j in 0..4 {
                            let s1 = if (signs2[l] & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                            let s2 = if (signs2[l] & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                            bsum2 += (grid1[j] as f32) * s1 * xb2[l * 8 + j];
                            bsum2 += (grid2[j] as f32) * s2 * xb2[l * 8 + j + 4];
                        }
                    }
                    sum += bsum2 * db2;
                }
            }
            Ok(sum)
        }
        other => Err(EngineError::UnsupportedDequantType(other)),
    }
}

/// Fused single-pass 2-vector quantized dot product returning
/// `(dot(dequant(row_bytes), x0), dot(dequant(row_bytes), x1))` while decoding
/// each quantized weight block only ONCE.
pub fn dot2_row_quantized(
    ggml_type: u32,
    row_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
) -> Result<(f32, f32), EngineError> {
    if x0.len() != x1.len() {
        return Err(EngineError::InvalidShape(format!(
            "dot2_row_quantized vector len mismatch: x0={} x1={}",
            x0.len(),
            x1.len()
        )));
    }
    let expected_bytes = row_byte_size(ggml_type, x0.len())?;
    if row_bytes.len() != expected_bytes {
        return Err(EngineError::InvalidShape(format!(
            "dot2_row_quantized buffer len {} != expected {} bytes for {} elements (ggml_type {})",
            row_bytes.len(),
            expected_bytes,
            x0.len(),
            ggml_type
        )));
    }
    if x0.is_empty() {
        return Ok((0.0, 0.0));
    }

    #[cfg(target_arch = "x86_64")]
    let has_avx2_fma =
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2_fma = false;

    match ggml_type {
        GGML_TYPE_F32 => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                // SAFETY: runtime AVX2+FMA feature check passed.
                return Ok(unsafe { avx2_kernels::dot2_f32(row_bytes, x0, x1) });
            }
            let (mut s0, mut s1) = (0.0_f32, 0.0_f32);
            for ((chunk, &v0), &v1) in row_bytes.chunks_exact(4).zip(x0.iter()).zip(x1.iter()) {
                let w = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                s0 += w * v0;
                s1 += w * v1;
            }
            Ok((s0, s1))
        }
        GGML_TYPE_F16 => {
            let (mut s0, mut s1) = (0.0_f32, 0.0_f32);
            for ((chunk, &v0), &v1) in row_bytes.chunks_exact(2).zip(x0.iter()).zip(x1.iter()) {
                let w = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
                s0 += w * v0;
                s1 += w * v1;
            }
            Ok((s0, s1))
        }
        GGML_TYPE_BF16 => {
            let (mut s0, mut s1) = (0.0_f32, 0.0_f32);
            for ((chunk, &v0), &v1) in row_bytes.chunks_exact(2).zip(x0.iter()).zip(x1.iter()) {
                let w = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
                s0 += w * v0;
                s1 += w * v1;
            }
            Ok((s0, s1))
        }
        GGML_TYPE_Q8_0 => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                // SAFETY: runtime AVX2+FMA feature check passed.
                return Ok(unsafe { avx2_kernels::dot2_q8_0(row_bytes, x0, x1) });
            }
            Ok((
                dot_row_quantized(ggml_type, row_bytes, x0)?,
                dot_row_quantized(ggml_type, row_bytes, x1)?,
            ))
        }
        GGML_TYPE_Q4_K => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                // SAFETY: runtime AVX2+FMA feature check passed.
                return Ok(unsafe { avx2_kernels::dot2_q4_k(row_bytes, x0, x1) });
            }
            Ok((
                dot_row_quantized(ggml_type, row_bytes, x0)?,
                dot_row_quantized(ggml_type, row_bytes, x1)?,
            ))
        }
        GGML_TYPE_Q6_K => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                // SAFETY: runtime AVX2+FMA feature check passed.
                return Ok(unsafe { avx2_kernels::dot2_q6_k(row_bytes, x0, x1) });
            }
            Ok((
                dot_row_quantized(ggml_type, row_bytes, x0)?,
                dot_row_quantized(ggml_type, row_bytes, x1)?,
            ))
        }
        GGML_TYPE_IQ4_NL => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                // SAFETY: runtime AVX2+FMA feature check passed.
                return Ok(unsafe { avx2_kernels::dot2_iq4_nl(row_bytes, x0, x1) });
            }
            Ok((
                dot_row_quantized(ggml_type, row_bytes, x0)?,
                dot_row_quantized(ggml_type, row_bytes, x1)?,
            ))
        }
        GGML_TYPE_IQ4_XS => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                // SAFETY: runtime AVX2+FMA feature check passed.
                return Ok(unsafe { avx2_kernels::dot2_iq4_xs(row_bytes, x0, x1) });
            }
            Ok((
                dot_row_quantized(ggml_type, row_bytes, x0)?,
                dot_row_quantized(ggml_type, row_bytes, x1)?,
            ))
        }
        GGML_TYPE_IQ3_XXS => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                // SAFETY: runtime AVX2+FMA feature check passed.
                return Ok(unsafe { avx2_kernels::dot2_iq3_xxs(row_bytes, x0, x1) });
            }
            Ok((
                dot_row_quantized(ggml_type, row_bytes, x0)?,
                dot_row_quantized(ggml_type, row_bytes, x1)?,
            ))
        }
        GGML_TYPE_IQ3_S => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                // SAFETY: runtime AVX2+FMA feature check passed.
                return Ok(unsafe { avx2_kernels::dot2_iq3_s(row_bytes, x0, x1) });
            }
            Ok((
                dot_row_quantized(ggml_type, row_bytes, x0)?,
                dot_row_quantized(ggml_type, row_bytes, x1)?,
            ))
        }
        other => Err(EngineError::UnsupportedDequantType(other)),
    }
}

fn validate_matvec_args(
    ggml_type: u32,
    weight_bytes: &[u8],
    rows: usize,
    cols: usize,
    x_len: usize,
    out_len: usize,
) -> Result<usize, EngineError> {
    if x_len != cols {
        return Err(EngineError::InvalidShape(format!(
            "matvec input len {} != cols {}",
            x_len, cols
        )));
    }
    if out_len != rows {
        return Err(EngineError::InvalidShape(format!(
            "matvec output len {} != rows {}",
            out_len, rows
        )));
    }
    let row_bytes = row_byte_size(ggml_type, cols)?;
    let expected_bytes = rows.checked_mul(row_bytes).ok_or_else(|| {
        EngineError::InvalidShape("matvec byte length overflow".into())
    })?;
    if weight_bytes.len() != expected_bytes {
        return Err(EngineError::InvalidShape(format!(
            "matvec weight_bytes len {} != expected {} ({}x{} ggml_type {})",
            weight_bytes.len(),
            expected_bytes,
            rows,
            cols,
            ggml_type
        )));
    }
    Ok(row_bytes)
}

pub fn expert_slice_bytes(
    ggml_type: u32,
    exps_bytes: &[u8],
    rows: usize,
    cols: usize,
    num_experts: usize,
    expert_idx: usize,
) -> Result<&[u8], EngineError> {
    if expert_idx >= num_experts {
        return Err(EngineError::InvalidShape(format!(
            "expert_idx {} out of bounds for {} experts",
            expert_idx, num_experts
        )));
    }
    let row_bytes = row_byte_size(ggml_type, cols)?;
    let expert_byte_len = rows.checked_mul(row_bytes).ok_or_else(|| {
        EngineError::InvalidShape("expert byte length overflow".into())
    })?;
    let total_expected = num_experts.checked_mul(expert_byte_len).ok_or_else(|| {
        EngineError::InvalidShape("total experts byte length overflow".into())
    })?;
    if exps_bytes.len() != total_expected {
        return Err(EngineError::InvalidShape(format!(
            "exps_bytes len {} != expected {} ({}x{}x{} ggml_type {})",
            exps_bytes.len(),
            total_expected,
            num_experts,
            rows,
            cols,
            ggml_type
        )));
    }
    let start = expert_idx * expert_byte_len;
    Ok(&exps_bytes[start..start + expert_byte_len])
}

#[inline]
fn use_q8k_iq3_avx2(ggml_type: u32, cols: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        (ggml_type == GGML_TYPE_IQ3_XXS || ggml_type == GGML_TYPE_IQ3_S)
            && cols % QK_K == 0
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ggml_type, cols);
        false
    }
}

/// Quantized matrix-vector multiply `out = W * x` where `W` has `rows` rows of
/// `cols` elements stored contiguously in `weight_bytes` (GGUF `[cols, rows]`).
///
/// Uses fused single-pass `dot_row_quantized` (AVX2+FMA on x86_64 across all
/// 10 ggml types), and integer `Q8_K` + AVX2 `maddubs`/`madd` kernels for
/// `IQ3_XXS` / `IQ3_S` with zero per-row heap allocation.
pub fn matvec_quantized(
    ggml_type: u32,
    weight_bytes: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), EngineError> {
    let row_bytes = validate_matvec_args(ggml_type, weight_bytes, rows, cols, x.len(), out.len())?;
    if rows == 0 {
        return Ok(());
    }

    #[cfg(target_arch = "x86_64")]
    if use_q8k_iq3_avx2(ggml_type, cols) {
        let q8k = quantize_f32_to_q8_k(x);
        if rows < 64 {
            for (r, y) in out.iter_mut().enumerate() {
                let row_slice = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
                // SAFETY: runtime AVX2+FMA check passed in `use_q8k_iq3_avx2`.
                *y = unsafe {
                    if ggml_type == GGML_TYPE_IQ3_XXS {
                        avx2_kernels::dot_iq3_xxs_q8k(row_slice, &q8k)
                    } else {
                        avx2_kernels::dot_iq3_s_q8k(row_slice, &q8k)
                    }
                };
            }
        } else {
            let chunk_rows = (rows / (rayon::current_num_threads() * 4)).max(16);
            out.par_chunks_mut(chunk_rows)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let row_start = chunk_idx * chunk_rows;
                    for (i, y) in out_chunk.iter_mut().enumerate() {
                        let r = row_start + i;
                        let row_slice = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
                        // SAFETY: runtime AVX2+FMA check passed in `use_q8k_iq3_avx2`.
                        *y = unsafe {
                            if ggml_type == GGML_TYPE_IQ3_XXS {
                                avx2_kernels::dot_iq3_xxs_q8k(row_slice, &q8k)
                            } else {
                                avx2_kernels::dot_iq3_s_q8k(row_slice, &q8k)
                            }
                        };
                    }
                });
        }
        return Ok(());
    }

    if rows < 64 {
        for (r, y) in out.iter_mut().enumerate() {
            let row_slice = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
            *y = dot_row_quantized(ggml_type, row_slice, x)?;
        }
    } else {
        let chunk_rows = (rows / (rayon::current_num_threads() * 4)).max(16);
        out.par_chunks_mut(chunk_rows)
            .enumerate()
            .try_for_each(|(chunk_idx, out_chunk)| -> Result<(), EngineError> {
                let row_start = chunk_idx * chunk_rows;
                for (i, y) in out_chunk.iter_mut().enumerate() {
                    let r = row_start + i;
                    let row_slice = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
                    *y = dot_row_quantized(ggml_type, row_slice, x)?;
                }
                Ok(())
            })?;
    }
    Ok(())
}

/// Single-threaded quantized matrix-vector multiply `out = W * x` with zero
/// Rayon spawn overhead (used inside outer parallel loops over active experts).
pub fn matvec_quantized_serial(
    ggml_type: u32,
    weight_bytes: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), EngineError> {
    let row_bytes = validate_matvec_args(ggml_type, weight_bytes, rows, cols, x.len(), out.len())?;
    if rows == 0 {
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    if use_q8k_iq3_avx2(ggml_type, cols) {
        let q8k = quantize_f32_to_q8_k(x);
        for (r, y) in out.iter_mut().enumerate() {
            let row_slice = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
            // SAFETY: runtime AVX2+FMA check passed in `use_q8k_iq3_avx2`.
            *y = unsafe {
                if ggml_type == GGML_TYPE_IQ3_XXS {
                    avx2_kernels::dot_iq3_xxs_q8k(row_slice, &q8k)
                } else {
                    avx2_kernels::dot_iq3_s_q8k(row_slice, &q8k)
                }
            };
        }
        return Ok(());
    }
    for (r, y) in out.iter_mut().enumerate() {
        let row_slice = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
        *y = dot_row_quantized(ggml_type, row_slice, x)?;
    }
    Ok(())
}

/// Single-threaded batched 2-token quantized matrix-vector multiply sharing one
/// pass over `weight_bytes` (used when both speculative tokens hit the same expert).
#[allow(clippy::too_many_arguments)]
pub fn matvec2_quantized_serial(
    ggml_type: u32,
    weight_bytes: &[u8],
    rows: usize,
    cols: usize,
    x0: &[f32],
    x1: &[f32],
    out0: &mut [f32],
    out1: &mut [f32],
) -> Result<(), EngineError> {
    let row_bytes =
        validate_matvec_args(ggml_type, weight_bytes, rows, cols, x0.len(), out0.len())?;
    if x1.len() != cols || out1.len() != rows {
        return Err(EngineError::InvalidShape(format!(
            "matvec2_quantized_serial second vector mismatch: x1={} (cols={}) out1={} (rows={})",
            x1.len(),
            cols,
            out1.len(),
            rows
        )));
    }
    if rows == 0 {
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    if use_q8k_iq3_avx2(ggml_type, cols) {
        let q8k_0 = quantize_f32_to_q8_k(x0);
        let q8k_1 = quantize_f32_to_q8_k(x1);
        for r in 0..rows {
            let row_slice = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
            // SAFETY: runtime AVX2+FMA check passed in `use_q8k_iq3_avx2`.
            let (v0, v1) = unsafe {
                if ggml_type == GGML_TYPE_IQ3_XXS {
                    avx2_kernels::dot2_iq3_xxs_q8k(row_slice, &q8k_0, &q8k_1)
                } else {
                    avx2_kernels::dot2_iq3_s_q8k(row_slice, &q8k_0, &q8k_1)
                }
            };
            out0[r] = v0;
            out1[r] = v1;
        }
        return Ok(());
    }
    for r in 0..rows {
        let row_slice = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
        let (v0, v1) = dot2_row_quantized(ggml_type, row_slice, x0, x1)?;
        out0[r] = v0;
        out1[r] = v1;
    }
    Ok(())
}

/// Quantized matrix-vector argmax over an explicit `row_indices` subset of `W`,
/// computing AVX2+FMA `dot_row_quantized` ONLY for `row_indices` and returning
/// the winning `(row_id, max_logit)`.
pub fn matvec_subset_quantized(
    ggml_type: u32,
    weight_bytes: &[u8],
    cols: usize,
    row_indices: &[usize],
    x: &[f32],
) -> Result<(u32, f32), EngineError> {
    if row_indices.is_empty() {
        return Err(EngineError::InvalidShape(
            "matvec_subset_quantized requires non-empty row_indices".into(),
        ));
    }
    if x.len() != cols {
        return Err(EngineError::InvalidShape(format!(
            "matvec_subset_quantized input len {} != cols {}",
            x.len(),
            cols
        )));
    }
    let row_bytes = row_byte_size(ggml_type, cols)?;
    if row_bytes == 0 {
        return Err(EngineError::InvalidShape(
            "matvec_subset_quantized row_bytes cannot be 0".into(),
        ));
    }
    let total_rows = weight_bytes.len() / row_bytes;
    for &r in row_indices {
        if r >= total_rows {
            return Err(EngineError::InvalidShape(format!(
                "matvec_subset_quantized row index {} out of bounds ({} rows)",
                r, total_rows
            )));
        }
    }

    if row_indices.len() < 128 {
        let mut best_id = u32::MAX;
        let mut best_val = f32::NEG_INFINITY;
        for &r in row_indices {
            let off = r * row_bytes;
            let val = dot_row_quantized(ggml_type, &weight_bytes[off..off + row_bytes], x)?;
            let id = r as u32;
            if val > best_val || (val == best_val && id < best_id) {
                best_val = val;
                best_id = id;
            }
        }
        return Ok((best_id, best_val));
    }

    let chunk_size = (row_indices.len() / (rayon::current_num_threads() * 4)).max(64);
    let partials: Vec<(u32, f32)> = row_indices
        .par_chunks(chunk_size)
        .map(|chunk| -> Result<(u32, f32), EngineError> {
            let mut best_id = u32::MAX;
            let mut best_val = f32::NEG_INFINITY;
            for &r in chunk {
                let off = r * row_bytes;
                let val = dot_row_quantized(ggml_type, &weight_bytes[off..off + row_bytes], x)?;
                let id = r as u32;
                if val > best_val || (val == best_val && id < best_id) {
                    best_val = val;
                    best_id = id;
                }
            }
            Ok((best_id, best_val))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut best_id = u32::MAX;
    let mut best_val = f32::NEG_INFINITY;
    for (id, val) in partials {
        if val > best_val || (val == best_val && id < best_id) {
            best_val = val;
            best_id = id;
        }
    }
    Ok((best_id, best_val))
}

/// Batched 2-token quantized matrix-vector multiply `out0 = W * x0`, `out1 = W * x1`
/// sharing a single pass over `weight_bytes` (half the weight-bandwidth traffic
/// during speculative 2-token verification).
#[allow(clippy::too_many_arguments)]
pub fn matvec2_quantized(
    ggml_type: u32,
    weight_bytes: &[u8],
    rows: usize,
    cols: usize,
    x0: &[f32],
    x1: &[f32],
    out0: &mut [f32],
    out1: &mut [f32],
) -> Result<(), EngineError> {
    let row_bytes =
        validate_matvec_args(ggml_type, weight_bytes, rows, cols, x0.len(), out0.len())?;
    if x1.len() != cols || out1.len() != rows {
        return Err(EngineError::InvalidShape(format!(
            "matvec2_quantized second vector mismatch: x1={} (cols={}) out1={} (rows={})",
            x1.len(),
            cols,
            out1.len(),
            rows
        )));
    }
    if rows == 0 {
        return Ok(());
    }

    #[cfg(target_arch = "x86_64")]
    if use_q8k_iq3_avx2(ggml_type, cols) {
        let q8k_0 = quantize_f32_to_q8_k(x0);
        let q8k_1 = quantize_f32_to_q8_k(x1);
        if rows < 64 {
            for r in 0..rows {
                let row_slice = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
                // SAFETY: runtime AVX2+FMA check passed in `use_q8k_iq3_avx2`.
                let (v0, v1) = unsafe {
                    if ggml_type == GGML_TYPE_IQ3_XXS {
                        avx2_kernels::dot2_iq3_xxs_q8k(row_slice, &q8k_0, &q8k_1)
                    } else {
                        avx2_kernels::dot2_iq3_s_q8k(row_slice, &q8k_0, &q8k_1)
                    }
                };
                out0[r] = v0;
                out1[r] = v1;
            }
        } else {
            let chunk_rows = (rows / (rayon::current_num_threads() * 4)).max(16);
            out0.par_chunks_mut(chunk_rows)
                .zip(out1.par_chunks_mut(chunk_rows))
                .enumerate()
                .for_each(|(chunk_idx, (c0, c1))| {
                    let row_start = chunk_idx * chunk_rows;
                    for i in 0..c0.len() {
                        let r = row_start + i;
                        let row_slice = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
                        // SAFETY: runtime AVX2+FMA check passed in `use_q8k_iq3_avx2`.
                        let (v0, v1) = unsafe {
                            if ggml_type == GGML_TYPE_IQ3_XXS {
                                avx2_kernels::dot2_iq3_xxs_q8k(row_slice, &q8k_0, &q8k_1)
                            } else {
                                avx2_kernels::dot2_iq3_s_q8k(row_slice, &q8k_0, &q8k_1)
                            }
                        };
                        c0[i] = v0;
                        c1[i] = v1;
                    }
                });
        }
        return Ok(());
    }

    if rows < 64 {
        for r in 0..rows {
            let row_slice = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
            let (v0, v1) = dot2_row_quantized(ggml_type, row_slice, x0, x1)?;
            out0[r] = v0;
            out1[r] = v1;
        }
    } else {
        let chunk_rows = (rows / (rayon::current_num_threads() * 4)).max(16);
        out0.par_chunks_mut(chunk_rows)
            .zip(out1.par_chunks_mut(chunk_rows))
            .enumerate()
            .try_for_each(|(chunk_idx, (c0, c1))| -> Result<(), EngineError> {
                let row_start = chunk_idx * chunk_rows;
                for i in 0..c0.len() {
                    let r = row_start + i;
                    let row_slice = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
                    let (v0, v1) = dot2_row_quantized(ggml_type, row_slice, x0, x1)?;
                    c0[i] = v0;
                    c1[i] = v1;
                }
                Ok(())
            })?;
    }
    Ok(())
}

/// Quantized matrix-vector multiply for a single `expert_idx` inside a 3D MoE
/// tensor (`exps_bytes`, GGUF `[cols, rows, num_experts]`).
pub fn matvec_expert_slice(
    ggml_type: u32,
    exps_bytes: &[u8],
    rows: usize,
    cols: usize,
    num_experts: usize,
    expert_idx: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), EngineError> {
    let slice = expert_slice_bytes(ggml_type, exps_bytes, rows, cols, num_experts, expert_idx)?;
    matvec_quantized(ggml_type, slice, rows, cols, x, out)
}

/// Single-threaded quantized matrix-vector multiply for a single `expert_idx`
/// inside a 3D MoE tensor (for outer-parallel MoE execution).
#[allow(clippy::too_many_arguments)]
pub fn matvec_expert_slice_serial(
    ggml_type: u32,
    exps_bytes: &[u8],
    rows: usize,
    cols: usize,
    num_experts: usize,
    expert_idx: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), EngineError> {
    let slice = expert_slice_bytes(ggml_type, exps_bytes, rows, cols, num_experts, expert_idx)?;
    matvec_quantized_serial(ggml_type, slice, rows, cols, x, out)
}

/// Single-threaded 2-token batched matrix-vector multiply for a shared
/// `expert_idx` inside a 3D MoE tensor.
#[allow(clippy::too_many_arguments)]
pub fn matvec2_expert_slice_serial(
    ggml_type: u32,
    exps_bytes: &[u8],
    rows: usize,
    cols: usize,
    num_experts: usize,
    expert_idx: usize,
    x0: &[f32],
    x1: &[f32],
    out0: &mut [f32],
    out1: &mut [f32],
) -> Result<(), EngineError> {
    let slice = expert_slice_bytes(ggml_type, exps_bytes, rows, cols, num_experts, expert_idx)?;
    matvec2_quantized_serial(ggml_type, slice, rows, cols, x0, x1, out0, out1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_and_byte_sizes_match_ggml_spec() {
        let expected = [
            (GGML_TYPE_F32, 1, 4),
            (GGML_TYPE_F16, 1, 2),
            (GGML_TYPE_BF16, 1, 2),
            (GGML_TYPE_Q8_0, 32, 34),
            (GGML_TYPE_Q4_K, 256, 144),
            (GGML_TYPE_Q6_K, 256, 210),
            (GGML_TYPE_IQ3_XXS, 256, 98),
            (GGML_TYPE_IQ4_NL, 32, 18),
            (GGML_TYPE_IQ3_S, 256, 110),
            (GGML_TYPE_IQ4_XS, 256, 136),
        ];
        for (ty, bs, tbs) in expected {
            assert_eq!(block_size(ty).unwrap(), bs);
            assert_eq!(type_byte_size(ty).unwrap(), tbs);
        }
        assert!(matches!(
            block_size(999),
            Err(EngineError::UnsupportedDequantType(999))
        ));
    }

    #[test]
    fn dequant_f32_f16_bf16_round_trip() {
        let vals = [1.5_f32, -2.25, 0.0, 42.0];
        let mut f32_bytes = Vec::new();
        let mut f16_bytes = Vec::new();
        let mut bf16_bytes = Vec::new();
        for &v in &vals {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
            f16_bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            bf16_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }

        let mut out = [0.0_f32; 4];
        dequantize_row(GGML_TYPE_F32, &f32_bytes, &mut out).unwrap();
        assert_eq!(out, vals);

        dequantize_row(GGML_TYPE_F16, &f16_bytes, &mut out).unwrap();
        assert_eq!(out, vals);

        dequantize_row(GGML_TYPE_BF16, &bf16_bytes, &mut out).unwrap();
        assert_eq!(out, vals);
    }

    #[test]
    fn dequant_q8_0_reference() {
        let mut block = [0u8; 34];
        let d = f16::from_f32(0.5);
        block[0..2].copy_from_slice(&d.to_le_bytes());
        for i in 0..32 {
            block[2 + i] = ((i as i8) - 16) as u8;
        }
        let mut out = [0.0_f32; 32];
        dequantize_row(GGML_TYPE_Q8_0, &block, &mut out).unwrap();
        assert!((out[0] - (-8.0)).abs() < 1e-6);
        assert!((out[16] - 0.0).abs() < 1e-6);
        assert!((out[31] - 7.5).abs() < 1e-6);
    }

    #[test]
    fn dequant_q4_k_reference() {
        // d = 1.0, dmin = 0.5, scale[0] = 2, scale[4] = 1 -> d1=2.0, min1=0.5
        // qs[0] = 0x53 -> low nibble 3 -> 2*3 - 0.5 = 5.5; high nibble 5 -> d2*5 - min2
        let mut block = [0u8; 144];
        block[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        block[4] = 2; // sc1 = 2
        block[5] = 4; // sc2 = 4
        block[8] = 1; // m1 = 1
        block[9] = 2; // m2 = 2
        block[16] = 0x53; // q[0]: low=3, high=5

        let mut out = [0.0_f32; 256];
        dequantize_row(GGML_TYPE_Q4_K, &block, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        assert!((out[0] - 5.5).abs() < 1e-5);
        assert!((out[32] - 19.0).abs() < 1e-5); // 4*5 - 0.5*2 = 19.0
    }

    #[test]
    fn dequant_q6_k_reference() {
        let mut block = [0u8; 210];
        block[208..210].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        block[192] = 2i8 as u8; // sc[0] = 2
        block[0] = 0x05; // q1 low4 = 5, qh[0] bits 0..1 = 1 -> (5 | 16) - 32 = -11
        block[128] = 0x01;

        let mut out = [0.0_f32; 256];
        dequantize_row(GGML_TYPE_Q6_K, &block, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        // d * sc[0] * q1 = 0.25 * 2 * (-11) = -5.5
        assert!((out[0] - (-5.5)).abs() < 1e-5);
    }

    #[test]
    fn dequant_iq4_nl_reference() {
        let mut block = [0u8; 18];
        block[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        // nibble 0 -> -127, nibble 15 -> 113
        block[2] = 0xF0;
        let mut out = [0.0_f32; 32];
        dequantize_row(GGML_TYPE_IQ4_NL, &block, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        assert!((out[0] - (-127.0)).abs() < 1e-5);
        assert!((out[16] - 113.0).abs() < 1e-5);
    }

    #[test]
    fn dequant_iq4_xs_reference() {
        let mut block = [0u8; 136];
        block[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        // For ib=0: ls = (scales_l[0] & 0xf) | ((scales_h & 3) << 4).
        // Set scales_h = 2 -> (2 << 4) = 32, scales_l[0] = 3 -> ls = 35 -> ls - 32 = 3 -> dl = 1.5
        block[2..4].copy_from_slice(&2u16.to_le_bytes());
        block[4] = 3;
        block[8] = 0x80; // low nibble 0 -> -127, high nibble 8 -> 1
        let mut out = [0.0_f32; 256];
        dequantize_row(GGML_TYPE_IQ4_XS, &block, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        assert!((out[0] - (-127.0 * 1.5)).abs() < 1e-4);
        assert!((out[16] - 1.5).abs() < 1e-4);
    }

    #[test]
    fn dequant_iq3_xxs_reference() {
        let mut block = [0u8; 98];
        block[0..2].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
        // ib32=0: aux32 = 0 -> ls=0, db = 2.0 * (0.5 + 0) * 0.5 = 0.5, signs = KSIGNS_IQ2XS[0] = 0 (all +1)
        // qs[0] = 0 -> IQ3XXS_GRID[0] = 0x04040404 -> bytes [4, 4, 4, 4] -> values 0.5 * 4 = 2.0
        let mut out = [0.0_f32; 256];
        dequantize_row(GGML_TYPE_IQ3_XXS, &block, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        assert_eq!(&out[0..4], &[2.0, 2.0, 2.0, 2.0]);

        // Set sign bit 0 in aux32: KSIGNS_IQ2XS[1] = 129 (bits 0 and 7 set -> j=0 and j+4=7 negated)
        block[66..70].copy_from_slice(&1u32.to_le_bytes());
        dequantize_row(GGML_TYPE_IQ3_XXS, &block, &mut out).unwrap();
        assert_eq!(&out[0..8], &[-2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, -2.0]);
    }

    #[test]
    fn dequant_iq3_s_reference() {
        let mut block = [0u8; 110];
        block[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        // scales[0] = 0x10 -> db1 = 1 * (1 + 0) = 1.0, db2 = 1 * (1 + 2) = 3.0
        block[106] = 0x10;
        // qs[0] = 1 -> IQ3S_GRID[1] = 0x01010103 -> le bytes [3, 1, 1, 1]
        block[2] = 1;
        // signs[0] = 0b0000_0001 -> element 0 negated
        block[74] = 1;
        let mut out = [0.0_f32; 256];
        dequantize_row(GGML_TYPE_IQ3_S, &block, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        assert_eq!(&out[0..4], &[-3.0, 1.0, 1.0, 1.0]);
        // In second 32-element half (out[32..36]), db2 = 3.0, grid = [1,1,1,1]
        assert_eq!(&out[32..36], &[3.0, 3.0, 3.0, 3.0]);
    }

    #[test]
    fn dequantize_to_candle_tensor_reverses_gguf_dims() {
        // GGUF dims [32, 2] -> 2 rows of 32 elements -> Candle shape [2, 32]
        let mut bytes = vec![0u8; 34 * 2];
        bytes[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        bytes[2] = 7;
        bytes[34..36].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        bytes[36] = 9;
        let t = dequantize_to_candle_tensor(&bytes, &[32, 2], GGML_TYPE_Q8_0, &Device::Cpu).unwrap();
        assert_eq!(t.dims(), &[2, 32]);
        let row0 = t.get(0).unwrap().to_vec1::<f32>().unwrap();
        let row1 = t.get(1).unwrap().to_vec1::<f32>().unwrap();
        assert!((row0[0] - 7.0).abs() < 1e-6);
        assert!((row1[0] - 9.0).abs() < 1e-6);
    }

    #[test]
    fn matvec_quantized_matches_dequantize_and_dot_across_all_10_types() {
        let all_types = [
            GGML_TYPE_F32,
            GGML_TYPE_F16,
            GGML_TYPE_BF16,
            GGML_TYPE_Q8_0,
            GGML_TYPE_Q4_K,
            GGML_TYPE_Q6_K,
            GGML_TYPE_IQ4_NL,
            GGML_TYPE_IQ4_XS,
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        ];
        // Use cols = 256 (divisible by all block sizes: 1, 32, 256) and rows = 70
        // (exercises both sequential <64 via expert slice and parallel >=64 path!).
        let cols = 256usize;
        let rows = 70usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.03125).sin()).collect();

        for ggml_type in all_types {
            let rbytes = row_byte_size(ggml_type, cols).unwrap();
            let mut weights = vec![0u8; rows * rbytes];
            for r in 0..rows {
                let row = &mut weights[r * rbytes..(r + 1) * rbytes];
                match ggml_type {
                    GGML_TYPE_F32 => {
                        for c in 0..cols {
                            let v = ((r * 7 + c) as f32) * 0.01 - 1.0;
                            row[c * 4..(c + 1) * 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    GGML_TYPE_F16 => {
                        for c in 0..cols {
                            let v = f16::from_f32(((r * 7 + c) as f32) * 0.01 - 1.0);
                            row[c * 2..(c + 1) * 2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    GGML_TYPE_BF16 => {
                        for c in 0..cols {
                            let v = bf16::from_f32(((r * 7 + c) as f32) * 0.01 - 1.0);
                            row[c * 2..(c + 1) * 2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    _ => {
                        let tbs = type_byte_size(ggml_type).unwrap();
                        for (b_idx, blk) in row.chunks_exact_mut(tbs).enumerate() {
                            for (i, byte) in blk.iter_mut().enumerate() {
                                *byte = ((r * 31 + b_idx * 17 + i * 13) & 0xFF) as u8;
                            }
                            let scale = f16::from_f32(0.05 + (r as f32) * 0.002);
                            if ggml_type == GGML_TYPE_Q6_K {
                                blk[208..210].copy_from_slice(&scale.to_le_bytes());
                            } else {
                                blk[0..2].copy_from_slice(&scale.to_le_bytes());
                            }
                            if ggml_type == GGML_TYPE_Q4_K {
                                blk[2..4].copy_from_slice(&f16::from_f32(0.02).to_le_bytes());
                            }
                        }
                    }
                }
            }

            let mut out = vec![0.0_f32; rows];
            matvec_quantized(ggml_type, &weights, rows, cols, &x, &mut out).unwrap();

            let mut row_f32 = vec![0.0_f32; cols];
            let mut expected_vec = vec![0.0_f32; rows];
            for r in 0..rows {
                dequantize_row(ggml_type, &weights[r * rbytes..(r + 1) * rbytes], &mut row_f32)
                    .unwrap();
                let expected: f32 = row_f32.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
                expected_vec[r] = expected;
                assert!(out[r].is_finite(), "non-finite output for type {}", ggml_type);
                if ggml_type == GGML_TYPE_IQ3_XXS || ggml_type == GGML_TYPE_IQ3_S {
                    let l1_w: f32 = row_f32.iter().map(|v| v.abs()).sum();
                    let tol = 1e-3 + 0.005 * l1_w;
                    assert!(
                        (out[r] - expected).abs() <= tol,
                        "Q8_K mismatch for type {} row {}: got {} vs {} (tol={})",
                        ggml_type,
                        r,
                        out[r],
                        expected,
                        tol
                    );
                } else {
                    let tol = 1e-3 + 1e-5 * expected.abs();
                    assert!(
                        (out[r] - expected).abs() <= tol,
                        "mismatch for type {} row {}: got {} vs {} (tol={})",
                        ggml_type,
                        r,
                        out[r],
                        expected,
                        tol
                    );
                }
            }
            if ggml_type == GGML_TYPE_IQ3_XXS || ggml_type == GGML_TYPE_IQ3_S {
                let dot_ab: f64 = out.iter().zip(&expected_vec).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                let norm_a: f64 = out.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
                let norm_b: f64 = expected_vec.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
                let cos = dot_ab / (norm_a * norm_b).max(1e-12);
                assert!(cos > 0.999, "cosine similarity {} <= 0.999 for type {}", cos, ggml_type);
            }
        }
    }

    #[test]
    fn matvec_expert_slice_selects_requested_expert() {
        let cols = 256usize;
        let rows = 4usize;
        let num_experts = 3usize;
        let rbytes = row_byte_size(GGML_TYPE_IQ3_XXS, cols).unwrap();
        let mut exps = vec![0u8; num_experts * rows * rbytes];
        for e in 0..num_experts {
            for r in 0..rows {
                let start = (e * rows + r) * rbytes;
                exps[start..start + 2]
                    .copy_from_slice(&f16::from_f32((e + 1) as f32 * 0.25).to_le_bytes());
                exps[start + 2] = (e * 11 + r) as u8;
            }
        }

        let x = vec![1.0_f32; cols];
        let mut out_expert = vec![0.0_f32; rows];
        matvec_expert_slice(
            GGML_TYPE_IQ3_XXS,
            &exps,
            rows,
            cols,
            num_experts,
            2,
            &x,
            &mut out_expert,
        )
        .unwrap();

        let exp2_bytes = &exps[2 * rows * rbytes..3 * rows * rbytes];
        let mut out_direct = vec![0.0_f32; rows];
        matvec_quantized(GGML_TYPE_IQ3_XXS, exp2_bytes, rows, cols, &x, &mut out_direct).unwrap();
        assert_eq!(out_expert, out_direct);
    }

    #[test]
    fn dot_row_quantized_matches_reference_across_all_10_types() {
        let all_types = [
            GGML_TYPE_F32,
            GGML_TYPE_F16,
            GGML_TYPE_BF16,
            GGML_TYPE_Q8_0,
            GGML_TYPE_Q4_K,
            GGML_TYPE_Q6_K,
            GGML_TYPE_IQ4_NL,
            GGML_TYPE_IQ4_XS,
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        ];
        // Test 2048 elements (matching Qwen4 hidden_size) to thoroughly exercise AVX2+FMA.
        let cols = 2048usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.0173).cos()).collect();

        for ggml_type in all_types {
            let rbytes = row_byte_size(ggml_type, cols).unwrap();
            let mut row = vec![0u8; rbytes];
            match ggml_type {
                GGML_TYPE_F32 => {
                    for c in 0..cols {
                        let v = ((c as f32) * 0.013).sin();
                        row[c * 4..(c + 1) * 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                GGML_TYPE_F16 => {
                    for c in 0..cols {
                        let v = f16::from_f32(((c as f32) * 0.013).sin());
                        row[c * 2..(c + 1) * 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
                GGML_TYPE_BF16 => {
                    for c in 0..cols {
                        let v = bf16::from_f32(((c as f32) * 0.013).sin());
                        row[c * 2..(c + 1) * 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
                _ => {
                    let tbs = type_byte_size(ggml_type).unwrap();
                    for (b_idx, blk) in row.chunks_exact_mut(tbs).enumerate() {
                        for (i, byte) in blk.iter_mut().enumerate() {
                            *byte = ((b_idx * 43 + i * 19 + 7) & 0xFF) as u8;
                        }
                        let scale = f16::from_f32(0.03 + (b_idx as f32) * 0.005);
                        if ggml_type == GGML_TYPE_Q6_K {
                            blk[208..210].copy_from_slice(&scale.to_le_bytes());
                        } else {
                            blk[0..2].copy_from_slice(&scale.to_le_bytes());
                        }
                        if ggml_type == GGML_TYPE_Q4_K {
                            blk[2..4].copy_from_slice(&f16::from_f32(0.015).to_le_bytes());
                        }
                    }
                }
            }

            let fused = dot_row_quantized(ggml_type, &row, &x).unwrap();
            let mut deq = vec![0.0_f32; cols];
            dequantize_row(ggml_type, &row, &mut deq).unwrap();
            let reference: f32 = deq.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
            assert!(fused.is_finite(), "non-finite dot for type {}", ggml_type);
            assert!(
                (fused - reference).abs() < 1e-3,
                "dot_row_quantized mismatch for type {}: got {} vs {}",
                ggml_type,
                fused,
                reference
            );
        }
    }

    #[test]
    fn matvec_serial_and_matvec2_match_matvec_quantized() {
        let rows = 80usize;
        let cols = 256usize;
        let x0: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.013).sin()).collect();
        let x1: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.029).cos()).collect();

        let rbytes = row_byte_size(GGML_TYPE_Q4_K, cols).unwrap();
        let mut weights = vec![0u8; rows * rbytes];
        for (b_idx, blk) in weights.chunks_exact_mut(144).enumerate() {
            for (i, byte) in blk.iter_mut().enumerate() {
                *byte = ((b_idx * 31 + i * 17 + 5) & 0xFF) as u8;
            }
            blk[0..2].copy_from_slice(&f16::from_f32(0.025).to_le_bytes());
            blk[2..4].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
        }

        let mut par0 = vec![0.0_f32; rows];
        let mut par1 = vec![0.0_f32; rows];
        let mut ser0 = vec![0.0_f32; rows];
        let mut b0 = vec![0.0_f32; rows];
        let mut b1 = vec![0.0_f32; rows];

        matvec_quantized(GGML_TYPE_Q4_K, &weights, rows, cols, &x0, &mut par0).unwrap();
        matvec_quantized(GGML_TYPE_Q4_K, &weights, rows, cols, &x1, &mut par1).unwrap();
        matvec_quantized_serial(GGML_TYPE_Q4_K, &weights, rows, cols, &x0, &mut ser0).unwrap();
        matvec2_quantized(GGML_TYPE_Q4_K, &weights, rows, cols, &x0, &x1, &mut b0, &mut b1).unwrap();

        assert_eq!(ser0, par0);
        assert_eq!(b0, par0);
        assert_eq!(b1, par1);
    }

    #[test]
    fn dot2_row_quantized_matches_dot_row_across_all_10_types() {
        let all_types = [
            GGML_TYPE_F32,
            GGML_TYPE_F16,
            GGML_TYPE_BF16,
            GGML_TYPE_Q8_0,
            GGML_TYPE_Q4_K,
            GGML_TYPE_Q6_K,
            GGML_TYPE_IQ4_NL,
            GGML_TYPE_IQ4_XS,
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        ];
        let cols = 2048usize;
        let x0: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.0173).cos()).collect();
        let x1: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.0231).sin()).collect();

        for ggml_type in all_types {
            let rbytes = row_byte_size(ggml_type, cols).unwrap();
            let mut row = vec![0u8; rbytes];
            match ggml_type {
                GGML_TYPE_F32 => {
                    for c in 0..cols {
                        let v = ((c as f32) * 0.013).sin();
                        row[c * 4..(c + 1) * 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                GGML_TYPE_F16 => {
                    for c in 0..cols {
                        let v = f16::from_f32(((c as f32) * 0.013).sin());
                        row[c * 2..(c + 1) * 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
                GGML_TYPE_BF16 => {
                    for c in 0..cols {
                        let v = bf16::from_f32(((c as f32) * 0.013).sin());
                        row[c * 2..(c + 1) * 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
                _ => {
                    let tbs = type_byte_size(ggml_type).unwrap();
                    for (b_idx, blk) in row.chunks_exact_mut(tbs).enumerate() {
                        for (i, byte) in blk.iter_mut().enumerate() {
                            *byte = ((b_idx * 43 + i * 19 + 7) & 0xFF) as u8;
                        }
                        let scale = f16::from_f32(0.03 + (b_idx as f32) * 0.005);
                        if ggml_type == GGML_TYPE_Q6_K {
                            blk[208..210].copy_from_slice(&scale.to_le_bytes());
                        } else {
                            blk[0..2].copy_from_slice(&scale.to_le_bytes());
                        }
                        if ggml_type == GGML_TYPE_Q4_K {
                            blk[2..4].copy_from_slice(&f16::from_f32(0.015).to_le_bytes());
                        }
                    }
                }
            }

            let r0 = dot_row_quantized(ggml_type, &row, &x0).unwrap();
            let r1 = dot_row_quantized(ggml_type, &row, &x1).unwrap();
            let (d0, d1) = dot2_row_quantized(ggml_type, &row, &x0, &x1).unwrap();
            assert!((d0 - r0).abs() < 1e-3, "dot2 x0 mismatch type {}: {} vs {}", ggml_type, d0, r0);
            assert!((d1 - r1).abs() < 1e-3, "dot2 x1 mismatch type {}: {} vs {}", ggml_type, d1, r1);
        }
    }

    #[test]
    fn row_byte_size_checks_overflow() {
        assert!(row_byte_size(GGML_TYPE_F32, usize::MAX).is_err());
        assert!(row_byte_size(GGML_TYPE_F16, (usize::MAX / 2) + 1).is_err());
    }

    #[test]
    fn matvec_subset_quantized_matches_full_argmax() {
        let rows = 300usize;
        let cols = 256usize;
        let rbytes = row_byte_size(GGML_TYPE_Q8_0, cols).unwrap();
        let mut weights = vec![0u8; rows * rbytes];
        for r in 0..rows {
            let off = r * rbytes;
            let scale = f16::from_f32(0.02 + ((r % 13) as f32) * 0.005);
            for blk_idx in 0..(cols / 32) {
                let b = &mut weights[off + blk_idx * 34..off + (blk_idx + 1) * 34];
                b[0..2].copy_from_slice(&scale.to_le_bytes());
                for i in 0..32 {
                    b[2 + i] = (((r * 17 + blk_idx * 31 + i) % 127) as i8) as u8;
                }
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.019).cos()).collect();
        let mut full_out = vec![0.0_f32; rows];
        matvec_quantized(GGML_TYPE_Q8_0, &weights, rows, cols, &x, &mut full_out).unwrap();

        let subset: Vec<usize> = (0..rows).step_by(3).collect();
        let (sub_id, sub_logit) =
            matvec_subset_quantized(GGML_TYPE_Q8_0, &weights, cols, &subset, &x).unwrap();
        let (exp_id, exp_logit) = subset
            .iter()
            .map(|&r| (r as u32, full_out[r]))
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .unwrap();
        assert_eq!(sub_id, exp_id);
        assert!((sub_logit - exp_logit).abs() < 1e-4);
    }

    #[test]
    fn iq3_q8k_avx2_and_dot2_match_f32_reference_accurately() {
        let cols = 2048usize;
        let rows = 32usize;
        let x0: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.0173).cos()).collect();
        let x1: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.0231).sin()).collect();
        let q8k_0 = quantize_f32_to_q8_k(&x0);
        let q8k_1 = quantize_f32_to_q8_k(&x1);

        for ggml_type in [GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S] {
            let rbytes = row_byte_size(ggml_type, cols).unwrap();
            let tbs = type_byte_size(ggml_type).unwrap();
            let mut weights = vec![0u8; rows * rbytes];
            let mut ref0 = Vec::with_capacity(rows);
            let mut ref1 = Vec::with_capacity(rows);
            let mut got0 = Vec::with_capacity(rows);
            let mut got1 = Vec::with_capacity(rows);

            for r in 0..rows {
                let row = &mut weights[r * rbytes..(r + 1) * rbytes];
                for (b_idx, blk) in row.chunks_exact_mut(tbs).enumerate() {
                    for (i, byte) in blk.iter_mut().enumerate() {
                        *byte = ((r * 37 + b_idx * 43 + i * 19 + 7) & 0xFF) as u8;
                    }
                    let scale = f16::from_f32(0.03 + ((r + b_idx) as f32) * 0.004);
                    blk[0..2].copy_from_slice(&scale.to_le_bytes());
                }

                let mut deq = vec![0.0_f32; cols];
                dequantize_row(ggml_type, row, &mut deq).unwrap();
                let r0: f32 = deq.iter().zip(&x0).map(|(&a, &b)| a * b).sum();
                let r1: f32 = deq.iter().zip(&x1).map(|(&a, &b)| a * b).sum();
                let l1_w: f32 = deq.iter().map(|v| v.abs()).sum();

                let q0 = if ggml_type == GGML_TYPE_IQ3_XXS {
                    dot_iq3_xxs_q8k_avx2(row, &q8k_0)
                } else {
                    dot_iq3_s_q8k_avx2(row, &q8k_0)
                };
                let q1 = if ggml_type == GGML_TYPE_IQ3_XXS {
                    dot_iq3_xxs_q8k_avx2(row, &q8k_1)
                } else {
                    dot_iq3_s_q8k_avx2(row, &q8k_1)
                };
                let (d0, d1) = if ggml_type == GGML_TYPE_IQ3_XXS {
                    dot2_iq3_xxs_q8k_avx2(row, &q8k_0, &q8k_1)
                } else {
                    dot2_iq3_s_q8k_avx2(row, &q8k_0, &q8k_1)
                };

                assert_eq!(d0, q0, "dot2.0 must match dot for type {}", ggml_type);
                assert_eq!(d1, q1, "dot2.1 must match dot for type {}", ggml_type);
                let bound = 1e-3 + 0.005 * l1_w;
                assert!(
                    (q0 - r0).abs() <= bound,
                    "type {} row {} x0 err {} > bound {}",
                    ggml_type,
                    r,
                    (q0 - r0).abs(),
                    bound
                );
                assert!(
                    (q1 - r1).abs() <= bound,
                    "type {} row {} x1 err {} > bound {}",
                    ggml_type,
                    r,
                    (q1 - r1).abs(),
                    bound
                );

                ref0.push(r0);
                ref1.push(r1);
                got0.push(q0);
                got1.push(q1);
            }

            for (name, got, rf) in [("x0", &got0, &ref0), ("x1", &got1, &ref1)] {
                let dot: f64 = got.iter().zip(rf).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                let na: f64 = got.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
                let nb: f64 = rf.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
                let cos = dot / (na * nb).max(1e-12);
                assert!(
                    cos > 0.999,
                    "type {} {} cosine similarity {} <= 0.999",
                    ggml_type,
                    name,
                    cos
                );
            }
        }
    }
}
