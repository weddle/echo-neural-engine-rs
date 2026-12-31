//! Precomputed zero-allocation radix-2 Cooley-Tukey 512-point FFT and
//! Kaldi `ComputePowerSpectrum`.

use core::f32::consts::PI;

/// FFT length matching `round_to_power_of_two = 1` for 400-sample frames (`25 ms @ 16 kHz`).
pub const FFT_SIZE: usize = 512;
/// Number of unique power spectrum bins (`DC ..= Nyquist`, i.e., `0..=256`).
pub const POWER_SPECTRUM_BINS: usize = FFT_SIZE / 2 + 1;

/// Precomputed radix-2 Cooley-Tukey `512`-point FFT tables.
#[derive(Clone, Debug)]
pub struct Radix2Fft512 {
    bitrev: [u16; FFT_SIZE],
    cos_twiddle: [f32; FFT_SIZE / 2],
    sin_twiddle: [f32; FFT_SIZE / 2],
}

impl Default for Radix2Fft512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Radix2Fft512 {
    /// Builds bit-reversal and twiddle factor tables once (zero heap allocation).
    pub fn new() -> Self {
        let mut bitrev = [0u16; FFT_SIZE];
        let bits = FFT_SIZE.trailing_zeros();
        for (i, slot) in bitrev.iter_mut().enumerate() {
            *slot = (i.reverse_bits() >> (usize::BITS - bits)) as u16;
        }

        let mut cos_twiddle = [0.0_f32; FFT_SIZE / 2];
        let mut sin_twiddle = [0.0_f32; FFT_SIZE / 2];
        for k in 0..(FFT_SIZE / 2) {
            let angle = -2.0_f32 * PI * (k as f32) / (FFT_SIZE as f32);
            cos_twiddle[k] = angle.cos();
            sin_twiddle[k] = angle.sin();
        }

        Self {
            bitrev,
            cos_twiddle,
            sin_twiddle,
        }
    }

    /// Runs an in-place forward complex 512-point DFT with zero heap allocation.
    pub fn forward_in_place(&self, re: &mut [f32; FFT_SIZE], im: &mut [f32; FFT_SIZE]) {
        // Bit-reversal permutation.
        for i in 0..FFT_SIZE {
            let j = self.bitrev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        self.butterflies(re, im);
    }

    fn butterflies(&self, re: &mut [f32; FFT_SIZE], im: &mut [f32; FFT_SIZE]) {
        let mut len = 2usize;
        while len <= FFT_SIZE {
            let half = len / 2;
            let stride = FFT_SIZE / len;
            for (r, i) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
                let (ur, vr) = r.split_at_mut(half);
                let (ui, vi) = i.split_at_mut(half);
                for j in 0..half {
                    let tw = j * stride;
                    let wr = self.cos_twiddle[tw];
                    let wi = self.sin_twiddle[tw];

                    let tr = wr * vr[j] - wi * vi[j];
                    let ti = wr * vi[j] + wi * vr[j];
                    vr[j] = ur[j] - tr;
                    vi[j] = ui[j] - ti;
                    ur[j] += tr;
                    ui[j] += ti;
                }
            }
            len <<= 1;
        }
    }

    /// Computes the Kaldi real-FFT power spectrum (`|X[k]|^2`, no `sqrt`), matching
    /// `libpryon.so` `kaldi::ComputePowerSpectrum`:
    /// - `power[0] = X_re[0]^2` (DC)
    /// - `power[k] = X_re[k]^2 + X_im[k]^2` for `k = 1..255`
    /// - `power[256] = X_re[256]^2` (Nyquist)
    pub fn compute_power_spectrum(
        &self,
        windowed_512: &[f32; FFT_SIZE],
        re_scratch: &mut [f32; FFT_SIZE],
        im_scratch: &mut [f32; FFT_SIZE],
        power_out: &mut [f32; POWER_SPECTRUM_BINS],
    ) {
        // Fuse the input copy with bit reversal. Imaginary zeros need no permutation.
        for (dst, &src) in re_scratch.iter_mut().zip(&self.bitrev) {
            *dst = windowed_512[src as usize];
        }
        im_scratch.fill(0.0);
        self.butterflies(re_scratch, im_scratch);

        power_out[0] = re_scratch[0] * re_scratch[0];
        for k in 1..(FFT_SIZE / 2) {
            let r = re_scratch[k];
            let i = im_scratch[k];
            power_out[k] = r * r + i * i;
        }
        power_out[FFT_SIZE / 2] = re_scratch[FFT_SIZE / 2] * re_scratch[FFT_SIZE / 2];
    }
}
