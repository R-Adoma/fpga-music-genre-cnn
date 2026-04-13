/*
 * conv1_calc.v
 * ------------
 * Convolutional MAC engine for Conv1:
 *   16 output channels in parallel, 1 input channel, 3x3 kernel.
 *
 * Fixed-point convention
 * ----------------------
 *   Pixels  : 8-bit unsigned [0..255], representing float in [0, 1]
 *             (normalised by the PS before streaming in).
 *   Weights : signed Q1.7 from conv1_weights.mem (parameter W_BITS).
 *   Bias    : signed Q1.7 from conv1_biases.mem (parameter B_BITS).
 *             Added at the accumulator level as (bias << FRAC_BITS) so that
 *             one unit of bias has the same scale as one full-intensity pixel
 *             (128) multiplied by one unit weight (1/128) = 1.
 *   Output  : 12-bit signed — accumulator bits [18:7], i.e. right-shift by
 *             FRAC_BITS=7.  This renormalises the Q1.7 weight scale back out
 *             so the output has the same pixel-magnitude interpretation as
 *             the downstream conv2 expects.
 *
 * Pipeline: 3 registered stages, latency = 3 cycles after valid_in.
 *
 *   Stage 1 — products : 9 parallel multiplies per output channel
 *   Stage 2 — tree sum : sum 9 products + bias
 *   Stage 3 — output   : extract and register 12-bit result per channel
 *
 * uses 144 multipliers (16 ch × 9 taps)
 */

module conv1_calc #(
    parameter OUT_CH      = 16,
    parameter FRAC_BITS   = 7,
    parameter OUT_SHIFT   = 1,   // extra post-MAC requantization shift
    parameter W_BITS      = 16,
    parameter B_BITS      = 16,
    parameter ACC_BITS    = 28,
    parameter WEIGHT_FILE = "conv1_weights.mem",
    parameter BIAS_FILE   = "conv1_biases.mem"
)(
    input  wire       clk,
    input  wire       rst_n,
    input  wire       valid_in,

    // 3×3 window from conv1_buf (8-bit unsigned)
    input  wire [7:0] w00, w01, w02,
    input  wire [7:0] w10, w11, w12,
    input  wire [7:0] w20, w21, w22,

    // OUT_CH parallel 12-bit signed outputs, packed low-to-high:
    //   data_out[11:0]   = channel 0
    //   data_out[23:12]  = channel 1  
    output reg  [OUT_CH*12-1:0] data_out,
    output reg                  valid_out
);

// Weight and bias memories
reg signed [W_BITS-1:0] weight [0:OUT_CH*9-1];
reg signed [B_BITS-1:0] biasmem [0:OUT_CH-1];

initial begin
    $readmemh(WEIGHT_FILE, weight);
    $readmemh(BIAS_FILE,   biasmem);
end

// Sign-extend 8-bit unsigned pixels to 9-bit signed for multiplier input.
// This ensures unsigned × signed arithmetic produces a correct 17-bit product.
wire signed [8:0] px [0:8];
assign px[0] = {1'b0, w00};  assign px[1] = {1'b0, w01};  assign px[2] = {1'b0, w02};
assign px[3] = {1'b0, w10};  assign px[4] = {1'b0, w11};  assign px[5] = {1'b0, w12};
assign px[6] = {1'b0, w20};  assign px[7] = {1'b0, w21};  assign px[8] = {1'b0, w22};

// Stage 1 registers: 9 products per output channel, ACC_BITS wide.
//   Both operands are sign-extended to ACC_BITS before the multiply so that
//   Verilog's self-determined sizing rule gives a full-width result rather
//   than truncating to max(9,8)=9 bits.
//   Max product magnitude: 255 × 127 = 32,385 << 2^19 (ACC_BITS-1), safe.
//   Nine ACC_BITS products sum to at most 291,465 << 2^19, also safe.
reg signed [ACC_BITS-1:0] prod [0:OUT_CH-1][0:8];
reg               valid_s1;

// Stage 2 registers: accumulator per channel.
//   acc = Σ_k prod[oc][k]  +  sign_extend(bias[oc]) << FRAC_BITS
//
// Bias shift: bias is Q1.7 like the weights, so to make it comparable to a
// product (pixel × weight), it must represent "an input of 1.0 times bias".
// Shifting left by FRAC_BITS (×128) achieves this — equivalent to a pixel
// value of 128 (half full-scale) times a weight of unity.
reg signed [ACC_BITS-1:0] acc [0:OUT_CH-1];
reg                        valid_s2;

// Stage 3 registers: extract output bits and pack.
reg signed [11:0] dout [0:OUT_CH-1];
reg signed [ACC_BITS-1:0] shifted;
reg signed [11:0] sat12_tmp;

integer oc, k;

// --- Stage 1: multiply ---
always @(posedge clk) begin
    if (!rst_n) begin
        valid_s1 <= 1'b0;
        for (oc = 0; oc < OUT_CH; oc = oc + 1)
            for (k = 0; k < 9; k = k + 1)
                prod[oc][k] <= {ACC_BITS{1'b0}};
    end else begin
        valid_s1 <= valid_in;
        for (oc = 0; oc < OUT_CH; oc = oc + 1)
            for (k = 0; k < 9; k = k + 1)
                // Sign-extend both operands to ACC_BITS before multiplying to avoid verilog auto truncate.
                prod[oc][k] <= {{(ACC_BITS-9){1'b0}}, px[k]} *
                               {{(ACC_BITS-W_BITS){weight[oc*9+k][W_BITS-1]}}, weight[oc*9+k]};
    end
end

// --- Stage 2: sum + bias ---
always @(posedge clk) begin
    if (!rst_n) begin
        valid_s2 <= 1'b0;
        for (oc = 0; oc < OUT_CH; oc = oc + 1)
            acc[oc] <= {ACC_BITS{1'b0}};
    end else begin
        valid_s2 <= valid_s1;
        for (oc = 0; oc < OUT_CH; oc = oc + 1)
            acc[oc] <= $signed(prod[oc][0]) + $signed(prod[oc][1]) +
                       $signed(prod[oc][2]) + $signed(prod[oc][3]) +
                       $signed(prod[oc][4]) + $signed(prod[oc][5]) +
                       $signed(prod[oc][6]) + $signed(prod[oc][7]) +
                       $signed(prod[oc][8]) +
                       // Bias: sign-extend to ACC_BITS then shift left FRAC_BITS
                       ({{(ACC_BITS-B_BITS){biasmem[oc][B_BITS-1]}}, biasmem[oc]} <<< FRAC_BITS);
    end
end

// --- Stage 3: extract 12-bit result and pack output bus ---
always @(posedge clk) begin
    if (!rst_n) begin
        valid_out <= 1'b0;
        data_out  <= {(OUT_CH*12){1'b0}};
        for (oc = 0; oc < OUT_CH; oc = oc + 1)
            dout[oc] <= 12'sd0;
    end else begin
        valid_out <= valid_s2;
        for (oc = 0; oc < OUT_CH; oc = oc + 1) begin
            // Right-shift by FRAC_BITS plus optional per-layer requantization.
            shifted = $signed(acc[oc]) >>> (FRAC_BITS + OUT_SHIFT);
            if (shifted > $signed(12'sh7ff))
                sat12_tmp = 12'sd2047;
            else if (shifted < $signed(12'sh800))
                sat12_tmp = 12'sh800;
            else
                sat12_tmp = shifted[11:0];
            dout[oc] <= sat12_tmp;
            // Pack directly so valid_out and data_out align.
            data_out[oc*12 +: 12] <= sat12_tmp;
        end
    end
end

endmodule
