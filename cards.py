SUITS = ("Spades", "Hearts", "Clubs", "Diamonds") # index is the value of suit
SYMBOLS = ("♠", "♥", "♣", "♦")
RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")


def suit(card: int) -> int:
    return card // 13


def rank(card: int) -> int:
    return (card % 13 - 1) % 13  # 2 = 0, ..., K = 11, A = 12


def card_name(card: int) -> str:
    return RANKS[card % 13] + SYMBOLS[suit(card)]


def beats(card: int, lead_card: int, trump_suit: int) -> bool:
    if suit(card) == suit(lead_card):
        return rank(card) > rank(lead_card)
    return suit(card) == trump_suit

def validate_card(card: int, legal_moves: list[int] | None = None) -> bool:
    if 0 <= card <= 52:
        if legal_moves is None:
            return True
        
        return True if card in legal_moves else False
        
    else:
        return False