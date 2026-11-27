use balatro_engine::data::*;

#[test]
fn prototypes() {
    assert_eq!(C::j_joker.proto().config.mult, Some(4.0));
    assert_eq!(C::from_key("v_tarot_merchant").unwrap().proto().config.extra_num(), Some(9.6 / 4.0));
    assert_eq!(pools::JOKER.len(), 150);
    assert_eq!(pools::RARITY.iter().map(|p| p.len()).sum::<usize>(), 150);
    assert_eq!(H::FlushFive.proto().l_chips, 50.0);
    assert_eq!(H::from_name("High Card"), Some(H::HighCard));
    assert_eq!(B::bl_final_vessel.proto().mult, Some(6.0));
    assert_eq!(T::tag_rare.proto().config.odds, Some(3.0));
    assert_eq!(NUM_CARDS, 52);
    for (i, c) in ALL_CENTERS.iter().enumerate() {
        assert_eq!(*c as usize, i);
        assert_eq!(C::from_key(c.key()), Some(*c));
    }
}
