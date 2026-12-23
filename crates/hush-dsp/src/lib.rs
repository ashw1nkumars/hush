pub const SAMPLE_RATE: usize = 48_000;
pub const WIN: usize = 960;
pub const HOP: usize = 480;
pub const N_BINS: usize = WIN / 2 + 1;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_geometry() {
        assert_eq!(WIN, 2 * HOP);
        assert_eq!(N_BINS, 481);
        assert_eq!(SAMPLE_RATE / 100, HOP);
    }
}
