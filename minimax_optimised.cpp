/*
the plan. to represent a state. (a, b, c, d) (relative rank card mask) * 4. the first will be the trump by convention
and then the rest will be in order of most amount of cards of a suit first. so b >= c >= d. the 1 in the mask will be the
leader by convention. then compress each one. the amount of tuples with a + b +c+d = n and the order of b,c,d as above 
is a lot smaller than 2 ^ amount. so compress and similarly compress.

optimisations:
we already did alpha beta pruning in the other file. made it 43 % quicker at layer 9;

future ones. multi threading. equivalent card pruning. iterating over shapes and masks instead of index and then decompressing.
and iterating over set bits rather than checking if bit is set.

iterating over set bits. made it on layers 9,10,11 10 - 20 % quicker. it also cleans code slightly.


when we ran it on 13.
Command being timed: "./minimax"
        User time (seconds): 4297.14
        System time (seconds): 23.84
        Percent of CPU this job got: 347%
        Elapsed (wall clock) time (h:mm:ss or m:ss): 20:42.10
        Average shared text size (kbytes): 0
        Average unshared data size (kbytes): 0
        Average stack size (kbytes): 0
        Average total size (kbytes): 0
        Maximum resident set size (kbytes): 2818772
        Average resident set size (kbytes): 0
        Major (requiring I/O) page faults: 4
        Minor (reclaiming a frame) page faults: 725421
        Voluntary context switches: 106
        Involuntary context switches: 2987
        Swaps: 0
        File system inputs: 3072
        File system outputs: 4819968
        Socket messages sent: 0
        Socket messages received: 0
        Signals delivered: 0
        Page size (bytes): 4096
        Exit status: 0



*/
#include <vector>
#include <array>
#include <cstdint>
#include <limits>
#include <iostream>
#include <bit>
#include <utility>
#include <algorithm>
#include <fstream>
#include <string>
#include <stdexcept>


static_assert(std::numeric_limits<unsigned int>::digits == 32, "unsigned int must be 32 bits");
using State = std::uint32_t;
using Mask = std::uint32_t;
using Shape = std::array<unsigned int, 4>; 
// shape is the tuple (a,b,c,d) which will tell us where to split. 
//b >= c >= d

using ShapeCompression = std::vector<std::array<std::array<unsigned int, 14>, 14>>;
// this has a mapping (a,b,c) \mapsto index. opposite of std::vector<Shape> which maps index to tuple (a,b,c,d)/Shape.

using Byte = std::uint8_t;

struct Successor {
    Shape shape;
    Mask mask;
    bool leader_won;
};


std::vector<Shape> shape_decompression(unsigned int n) {
    //index \mapsto tuple
    std::vector<Shape> solutions;

    for (unsigned int a = 0; a <= 13; ++a) {
		
        for (unsigned int b = 0; b <= 13; ++b) {
			
            for (unsigned int c = 0; c <= b; ++c) {
				
				unsigned int d = n - a - b - c;
				if(d <= 13 && c >= d && (a + b + c) <= n) {
					Shape solution = {a, b, c, d};
					solutions.push_back(solution);
                }
            }
        }
    }

    return solutions;
}


ShapeCompression shape_compression(const std::vector<Shape>& shapes) {
    // tuple \mapsto index
    ShapeCompression compression(14);

    // Mark invalid tuples.
    for (auto& plane : compression) {
        for (auto& row : plane) {
            row.fill(std::numeric_limits<unsigned int>::max());
        }
    }

    for (unsigned int i = 0; i < shapes.size(); ++i) {
        unsigned int a = shapes[i][0];
        unsigned int b = shapes[i][1];
        unsigned int c = shapes[i][2];

        compression[a][b][c] = i;
    }

    return compression;
}


std::vector<std::vector<Shape>> all_shape_decompression() {
    std::vector<std::vector<Shape>> v(14);

    for (unsigned int i = 0; i <= 13; ++i) {
        v[i] = shape_decompression(2 * i);
    }

    return v;
}


std::vector<ShapeCompression> all_shape_compression(const std::vector<std::vector<Shape>>& decompressed) {
	std::vector<ShapeCompression> v(14);
	
	for (unsigned int i = 0; i <= 13; ++i) {
		v[i] = shape_compression(decompressed[i]);
	}
	
	return v;
}


std::vector<Mask> ownership_mask_decompression(unsigned int n) {
    std::vector<Mask> masks;

    for (Mask m = 0; m < (1u << (2 * n)); ++m) {
        if (1u * std::popcount(m) == n) {
            masks.push_back(m);
        }
    }

    return masks;
}


std::vector<Mask> ownership_mask_compression(const std::vector<Mask>& masks) {
    std::vector<Mask> reverse_masks(masks.back() + 1, std::numeric_limits<Mask>::max());

    for(unsigned int i = 0; i < masks.size(); ++i){
        reverse_masks[masks[i]] = i;
    }

    return reverse_masks;
}


std::vector<std::vector<Mask>> ownership_mask_decompression_all() {
    std::vector<std::vector<Mask>> v(14);

    for(unsigned int i = 0; i <= 13; ++i) {
        v[i] = ownership_mask_decompression(i);
    }
    
    return v;

}


std::vector<std::vector<Mask>> ownership_mask_compression_all(const std::vector<std::vector<Mask>>& decompressed) {
    std::vector<std::vector<Mask>> v(14);

    for(unsigned int i = 0; i <= 13; ++i) {
        v[i] = ownership_mask_compression(decompressed[i]);
    }

    return v;
}


std::array<Mask, 4> get_suit_masks(const Shape& shape) {
    std::array<Mask, 4> suit_masks;

    suit_masks[0] = ( (1u << shape[0]) - 1u) << (shape[1] + shape[2] + shape[3]);
    suit_masks[1] = ( (1u << shape[1]) - 1u) << (shape[2] + shape[3]);
    suit_masks[2] = ( (1u << shape[2]) - 1u) << (shape[3]);
    suit_masks[3] = ( (1u << shape[3]) - 1u);

    return suit_masks;

}


Mask get_follower_moves(Mask suit_mask, Mask follower_mask) {
    return suit_mask & follower_mask ? suit_mask & follower_mask : follower_mask;
}


bool leader_wins(Mask leader_card, Mask follower_card, Mask led_suit_mask, Mask trump_mask) {
    if(led_suit_mask & follower_card) {
        if(follower_card > leader_card) {
            return false;
        }
        return true;
    }

    if(follower_card & trump_mask) {
        return false;
    }
    return true;
}


Mask remove_cards(Mask mask, unsigned int pos1, unsigned int pos2) {
    if (pos1 > pos2) {
        std::swap(pos1, pos2);
    }

    Mask start = mask & ((1u << pos1) - 1u);

    Mask middle = mask & ((1u << pos2) - 1u)
                       & ~((1u << (pos1 + 1)) - 1u);

    Mask end = mask & ~((1u << (pos2 + 1)) - 1u);

    return start | (middle >> 1) | (end >> 2);
}


void update_state(Shape& update, unsigned int leader_suit, unsigned int follower_suit, Mask& mask) {
    --update[leader_suit];
    --update[follower_suit];
    
    if(update[1] < update[2]) {
        unsigned int one_block = ( (1u << (update[1] + update[2] + update[3]) ) - 1) & mask;
        unsigned int two_block = ( (1u << (update[2] + update[3]) ) - 1) & mask;
        unsigned int three_block = ( (1u << update[3]) - 1) & mask;
        mask = mask ^ one_block;
        one_block = (one_block ^ two_block) >> update[2];
        two_block = (two_block ^ three_block) << update[1];
        mask = mask | two_block | one_block | three_block;
        std::swap(update[1], update[2]);
    }

    if(update[2] < update[3]) {
        unsigned int two_block = ( (1u << (update[2] + update[3]) ) - 1) & mask;
        unsigned int three_block = ( (1u << update[3]) - 1) & mask;
        mask = mask ^ two_block;
        two_block = (two_block ^ three_block) >> update[3];
        three_block <<= update[2];
        mask = mask | three_block | two_block;
        std::swap(update[2], update[3]);
    }

    if(update[1] < update[2]) {
        unsigned int one_block = ( (1u << (update[1] + update[2] + update[3]) ) - 1) & mask;
        unsigned int two_block = ( (1u << (update[2] + update[3]) ) - 1) & mask;
        unsigned int three_block = ( (1u << update[3]) - 1) & mask;
        mask = mask ^ one_block;
        one_block = (one_block ^ two_block) >> update[2];
        two_block = (two_block ^ three_block) << update[1];
        mask = mask | two_block | one_block | three_block;
        std::swap(update[1], update[2]);
    }

}


Successor get_successor_state(Mask ownership_mask, Shape shape, Mask leader_card, Mask follower_card, 
    const std::array<Mask, 4>& suit_masks) {

    Successor successor;
    unsigned int leader_suit = 0;
    unsigned int follower_suit = 0;

    for(unsigned int i = 0; i < 4; ++i){
        if(suit_masks[i] & leader_card){
            leader_suit = i;
        }

        if(suit_masks[i] & follower_card){
            follower_suit = i;
        }
    }

    successor.leader_won = leader_wins(leader_card, follower_card, suit_masks[leader_suit], suit_masks[0]);

    Mask new_mask = remove_cards(ownership_mask, std::countr_zero(leader_card), std::countr_zero(follower_card));
    update_state(shape, leader_suit, follower_suit, new_mask);

    unsigned int remaining = shape[0] + shape[1] + shape[2] + shape[3];

    successor.mask = successor.leader_won ? new_mask : (~new_mask & ((1u << remaining) - 1u));
    successor.shape = shape;

    return successor;

}


Byte get_tricks(const std::vector<Byte>& layer, State j) {
    return j % 2 ? layer[j / 2] >> 4 : layer[j / 2] & 0xF;
}


void set_tricks(std::vector<Byte>& layer, State j, Byte value) {
    if(j % 2) {
        layer[j / 2] &= 0xF;
        layer[j / 2] |= (value << 4);
    }
    else {
        layer[j / 2] &= 0xF0;
        layer[j / 2] |= value;
    }
}


State compress_state(
    Mask mask,
    const Shape& shape,
    const ShapeCompression& shape_table,
    const std::vector<Mask>& mask_table,
    unsigned int num_masks
) {
    unsigned int mask_index = mask_table[mask];
    unsigned int shape_index = shape_table[shape[0]][shape[1]][shape[2]];

    return num_masks * shape_index + mask_index;
}


std::pair<Mask, Shape> decompress_state(
    State j,
    const std::vector<Shape>& shape_table,
    const std::vector<Mask>& mask_table) {
    
    return {mask_table[j % mask_table.size()], shape_table[j / mask_table.size()]};

}


std::vector<std::vector<Byte>> solve(unsigned int bound_cards){

    if(bound_cards > 13) return {{}};
    std::vector<std::vector<Byte>> tricks;
    const std::vector<std::vector<Mask>> ownership_mask_decompression_vector= ownership_mask_decompression_all();
    const std::vector<std::vector<Mask>> ownership_mask_compression_vector= ownership_mask_compression_all(ownership_mask_decompression_vector);
    const std::vector<std::vector<Shape>> shape_decompression_vector = all_shape_decompression();
    const std::vector<ShapeCompression> shape_compression_vector = all_shape_compression(shape_decompression_vector);

    // base cases are done. tricks[0] = {0}
    tricks.emplace_back(1, 0);

    for(unsigned int cards = 1; cards <= bound_cards; ++cards) {

        unsigned int num_states = ownership_mask_decompression_vector[cards].size() * shape_decompression_vector[cards].size();
        unsigned int num_bytes = (num_states + 1u) / 2u;
        tricks.emplace_back(num_bytes, 0);

        #pragma omp parallel for schedule(static)
        for (unsigned int b = 0; b < num_bytes; ++b) {

            for(State i = 2u * b; i < 2u * b + 2u && i < num_states; ++i) {
                
                std::pair<Mask, Shape> decompressed_index = decompress_state(i, shape_decompression_vector[cards], ownership_mask_decompression_vector[cards]);
                std::array<Mask, 4> suit_masks = get_suit_masks(decompressed_index.second);
                unsigned int max_ = 0;

                for(unsigned int j = 0; j < suit_masks.size(); ++j) {

                    Mask leader_moves = suit_masks[j] & decompressed_index.first;
                    
                    for(; leader_moves != 0; leader_moves &= leader_moves - 1u) {

                        Mask leader_move = leader_moves & -leader_moves;
                        unsigned int min_ = std::numeric_limits<unsigned int>::max();
                        Mask follower_moves = get_follower_moves(suit_masks[j], ~decompressed_index.first & ( (1u << (2 * cards) ) - 1u) );
                        
                        for(; follower_moves != 0; follower_moves &= follower_moves - 1) {

                            Mask follower_move = follower_moves & -follower_moves;
                            Successor successor_state = get_successor_state(decompressed_index.first, decompressed_index.second, 
                                leader_move, follower_move, suit_masks);
                            State successor_index = 
                            shape_compression_vector[cards - 1][successor_state.shape[0]][successor_state.shape[1]][successor_state.shape[2]] 
                            * ownership_mask_decompression_vector[cards - 1].size()
                            + ownership_mask_compression_vector[cards - 1][successor_state.mask];
                            
                            if(successor_state.leader_won) {

                                min_ = std::min(min_, 1u + get_tricks(tricks[cards - 1], successor_index));
                            }
                            else {

                                min_ = std::min(min_, cards - 1u - get_tricks(tricks[cards - 1], successor_index));
                            }

                            if(min_ <= max_) break;
                            
                        }

                        max_ = std::max(max_, min_);
                        if(max_ == cards) break;
                        
                    }

                    if(max_ == cards) break;
                }

                set_tricks(tricks[cards], i, static_cast<uint8_t>(max_));
            }
        }

        std::cout << "layer " << cards << " done." << std::endl;
    }

    return tricks;
}


void save_tablebase(const std::vector<std::vector<Byte>>& tricks) {

    for (unsigned int n = 1; n < tricks.size(); ++n) {

        std::string filename = "layer_" + std::to_string(n) + ".bin";

        std::ofstream file(filename, std::ios::binary);

        if (!file) {
            throw std::runtime_error("Could not open " + filename);
        }

        file.write(
            reinterpret_cast<const char*>(tricks[n].data()),
            tricks[n].size()
        );

        file.close();

        if (!file) {
            throw std::runtime_error("Could not save " + filename);
        }
    }
}


int main() {
    auto tricks = solve(13);
    save_tablebase(tricks);
    return 0;
}






