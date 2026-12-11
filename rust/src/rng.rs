//! Deterministic SplitMix64 -- a tiny, dependency-free PRNG, so any randomised
//! run in this crate is reproducible from a single seed (no `rand` crate,
//! keeping the crate's minimal-dependency policy).
//!
//! Two users: `greedy_free`'s Newton restart points (its original home), and
//! the sweep's `--n-runs` first-index randomisation (see `sweep`'s doc for why
//! the first greedy pick of a cold start is a provable tie, making a uniform
//! draw over the pool a bias-free choice among equally optimal maximisers).

/// SplitMix64 state. `Rng::new(seed)` streams are deterministic; decorrelate
/// related streams by mixing a tag into the seed first, e.g.
/// `Rng::new(seed ^ tag.wrapping_mul(0x9E37_79B9_7F4A_7C15))` -- the pattern
/// `greedy_free::max_sigma2` already uses.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    /// Uniform in `0..n` (panics on `n == 0`), unbiased via rejection
    /// sampling: draws above the largest exact multiple of `n` are re-drawn
    /// instead of folded in by a plain modulo, which would over-weight small
    /// residues. The rejection zone is at most `n-1` out of 2^64 values, so
    /// for any realistic pool size a re-draw is astronomically rare.
    pub fn next_below(&mut self, n: usize) -> usize {
        assert!(n > 0, "next_below(0) is meaningless");
        let n = n as u64;
        let zone = u64::MAX - u64::MAX % n;
        loop {
            let v = self.next_u64();
            if v < zone {
                return (v % n) as usize;
            }
        }
    }
}
