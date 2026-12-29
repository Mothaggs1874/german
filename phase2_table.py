import numpy as np
from observation import Observation
from math import comb
from collections.abc import Sequence


def get_relative_ranks(hands: Sequence[Sequence[int]], suit: int, leader: int) -> bytes:
    relative = b""

    for i in range(suit * 13 + 1, (suit + 1) * 13):
        if i in hands[leader]:
            relative += b"\x01"

        if i in hands[1 - leader]:
            relative += b"\x00"

    if 13 * suit in hands[leader]:
        relative += b"\x01"

    if 13 * suit in hands[1 - leader]:
        relative += b"\x00"
    
    return relative[::-1]
    

def binary_bytes_to_int(b: bytes) -> int:
    number = 0
    for i in range(0, len(b)):
        number += b[i]
        number *= 2
    
    return number // 2


def observation_to_state(observation: Observation) -> tuple[tuple[int, int, int, int], int]:
    player_hand = observation.hand

    opposing_hand = [i for i in range(52) if i not in observation.player_history 
        and i not in observation.other_player_history
        and i not in player_hand]

    assert len(opposing_hand) == len(player_hand)
    hands = [opposing_hand, player_hand] if observation.player else [player_hand, opposing_hand]
    leader = observation.leader

    mask = get_relative_ranks(hands, observation.trump_suit, leader)
    splits = []
    non_trump_masks = []

    for i in range(4):
        if i != observation.trump_suit:
            mask_i = get_relative_ranks(hands, i, leader)
            non_trump_masks.append(mask_i)
            splits.append(len(mask_i))
    
    non_trump_masks.sort(reverse=True, key=len)
    splits.sort(reverse=True)

    splits = [len(mask)] + splits
    
    for i in range(3):
        mask += non_trump_masks[i]
    
    return tuple(splits), binary_bytes_to_int(mask) 


def compress_shape(shape: tuple[int, int, int, int]) -> int:
    ## this may be useless now
    target = sum(shape)
    solutions = 0

    for a in range(0, min(13, target) + 1):
        for b in range(0, min(13, target) + 1):
            for c in range(0, b + 1):
                d = target - a - b - c
                if 0 <= d <= c:
                    if shape == (a, b, c, d): return solutions
                    solutions += 1

    return -1
                

def compress_mask_list(bits: int) -> list[int]:
    solutions = np.full(1 << 2 * bits, -1, dtype=np.int32)
    found = 0

    for i in range(1 << bits * 2):
        if i.bit_count() == bits: 
            solutions[i] = found
            found += 1

    return solutions


def generate_shape_compression(n: int) -> dict[tuple[int, int, int, int], int]ct:
    compression = {}
    target = 2 * n

    for a in range(14):
        for b in range(14):
            for c in range(b + 1):
                d = target - a - b - c

                if 0 <= d <= c:
                    compression[(a, b, c, d)] = len(compression)

    return compression
                

def wins_phase_2(observation: Observation, shape_compression: dict[tuple[int, int, int, int], int], 
                    compression_list: np.ndarray, layer_13: np.memmap) -> int:
    # compression_list will have to be called in trainer so it can stay in ram
    # also use numpy array to save ram.
    #can maybe generalize function in the future

    assert observation.tricks_played == 13
    shape, mask = observation_to_state(observation)

    index = (
        shape_compression[shape] * comb(26, 13)
        + int(compression_list[mask])
    )

    byte = int(layer_13[index // 2])
    tricks = (byte >> (4 * (index % 2))) & 0xF

    if observation.player == observation.leader:
        return tricks

    return 13 - tricks



