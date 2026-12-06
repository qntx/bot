//! Unicode database version guard.

#[test]
fn unicode_normalization_is_unicode_17() {
    assert_eq!(unicode_normalization::UNICODE_VERSION, (17, 0, 0));
}
