use std::mem::size_of;
fn main() {
    use balatro_engine::*;
    println!("Game {}", size_of::<game::Game>());
    println!("PseudoRandom {}", size_of::<rng::PseudoRandom>());
    println!("RunState {}", size_of::<run::RunState>());
    println!("Card {}", size_of::<card::Card>());
    println!("Ability {}", size_of::<card::Ability>());
    println!("Extra {}", size_of::<data::Extra>());
    println!("PlayingCard {}", size_of::<card::PlayingCard>());
    println!("Deferred {}", size_of::<scoring::Deferred>());
}
