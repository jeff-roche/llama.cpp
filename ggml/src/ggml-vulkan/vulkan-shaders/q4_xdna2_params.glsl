layout(constant_id = 0) const uint activation_type = 0u;  // F32, F16, BF16

layout(push_constant) uniform PushConstants {
    uint N;
    uint M;
    uint K;
    uint kt;
    uint stride_b_k;
    uint stride_b;
    uint stride_d;
    uint batches_dim2;
    uint stride_b2;
    uint stride_b3;
    uint stride_d2;
    uint stride_d3;
    uint q4_k;
} p;

// Q4Xdna2Tile metadata: two binary16 factors and two coefficient words per row.
void q4_xdna2_k_group_params(uint tile_word, uint row, vec2 factors, out vec2 scales, out vec2 mins) {
    const uint packed = data_a[tile_word + 576u + row];
    scales = factors.x * vec2(bitfieldExtract(packed, 0, 6), bitfieldExtract(packed, 16, 6));
    mins = -factors.y * vec2(bitfieldExtract(packed, 6, 6), bitfieldExtract(packed, 22, 6));
}

void q4_xdna2_group_params(uint tile_word, uint row, out vec2 scales, out vec2 mins) {
    const vec2 factors = unpackHalf2x16(data_a[tile_word + 512u + row]);
    if (p.q4_k != 0u) {
        q4_xdna2_k_group_params(tile_word, row, factors, scales, mins);
    } else {
        scales = factors;
        mins = -8.0 * factors;
    }
}

uint q4_xdna2_batch_offset(uint stride2, uint stride3) {
    return (gl_WorkGroupID.z % p.batches_dim2) * stride2 + (gl_WorkGroupID.z / p.batches_dim2) * stride3;
}

float q4_xdna2_load_activation(uint row_start, uint k) {
    const uint index = row_start + k * p.stride_b_k;
    if (activation_type == 0u) {
        return uintBitsToFloat(data_b[index]);
    }

    const uint bits = (data_b[index >> 1u] >> ((index & 1u) * 16u)) & 0xffffu;
    return activation_type == 1u ? unpackHalf2x16(bits).x : uintBitsToFloat(bits << 16u);
}
