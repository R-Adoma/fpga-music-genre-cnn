/*
 * conv3_calc.v
 * ------------
 * Conv3 MAC engine with input-channel/time multiplexing.
 *
 * Input stream semantics:
 *   valid_in high delivers one term for the current output window:
 *     px_in  = activation for (ic_in, tap_in)
 *   first_in marks the first term of a window.
 *   last_in  marks the last term of a window.
 *
 * Computation per output channel oc:
 *   acc[oc] = sum over ic=0..31, tap=0..8 of (px * weight[oc,ic,tap])
 *   out[oc] = (acc[oc] + (bias[oc] << FRAC_BITS)) >>> FRAC_BITS
 *
 * 64 output channels are accumulated in parallel.
 */

module conv3_calc #(
    parameter IN_CH       = 32,
    parameter OUT_CH      = 64,
    parameter FRAC_BITS   = 7,
    parameter OUT_SHIFT   = 0,   // extra post-MAC requantization shift
    parameter W_BITS      = 8,
    parameter B_BITS      = 16,
    parameter ACC_BITS    = 32,
    parameter WEIGHT_FILE = "conv3_weights.mem",
    parameter BIAS_FILE   = "conv3_biases.mem"
)(
    input  wire                     clk,
    input  wire                     rst_n,
    input  wire                     valid_in,
    input  wire [7:0]               px_in,       // unsigned activation
    input  wire [$clog2(IN_CH)-1:0] ic_in,
    input  wire [3:0]               tap_in,      // 0..8
    input  wire                     first_in,
    input  wire                     last_in,

    output reg  [OUT_CH*12-1:0]     data_out,    // packed signed 12-bit outputs
    output reg                      valid_out
);

reg signed [W_BITS-1:0] weight [0:OUT_CH*IN_CH*9-1];
reg signed [B_BITS-1:0] biasmem [0:OUT_CH-1];

initial begin
    $readmemh(WEIGHT_FILE, weight);
    $readmemh(BIAS_FILE,   biasmem);
end

reg signed [ACC_BITS-1:0] acc [0:OUT_CH-1];

integer oc;
integer widx;
reg signed [ACC_BITS-1:0] prod;
reg signed [ACC_BITS-1:0] sum_curr;
reg signed [ACC_BITS-1:0] biased;
reg signed [ACC_BITS-1:0] shifted;
reg signed [11:0]         sat12_tmp;

always @(posedge clk) begin
    if (!rst_n) begin
        valid_out <= 1'b0;
        data_out  <= {(OUT_CH*12){1'b0}};
        for (oc = 0; oc < OUT_CH; oc = oc + 1)
            acc[oc] <= {ACC_BITS{1'b0}};
    end else begin
        valid_out <= 1'b0;

        if (valid_in) begin
            for (oc = 0; oc < OUT_CH; oc = oc + 1) begin
                widx = oc*IN_CH*9 + ic_in*9 + tap_in;

                // Force full-width multiply to avoid Verilog self-size truncation.
                prod = {{(ACC_BITS-8){1'b0}}, px_in} *
                       {{(ACC_BITS-W_BITS){weight[widx][W_BITS-1]}}, weight[widx]};

                if (first_in)
                    sum_curr = prod;
                else
                    sum_curr = acc[oc] + prod;

                acc[oc] <= sum_curr;

                if (last_in) begin
                    biased  = sum_curr + ({{(ACC_BITS-B_BITS){biasmem[oc][B_BITS-1]}}, biasmem[oc]} <<< FRAC_BITS);
                    shifted = $signed(biased) >>> (FRAC_BITS + OUT_SHIFT);
                    if (shifted > $signed(12'sh7ff))
                        sat12_tmp = 12'sd2047;
                    else if (shifted < $signed(12'sh800))
                        sat12_tmp = 12'sh800;
                    else
                        sat12_tmp = shifted[11:0];
                    data_out[oc*12 +: 12] <= sat12_tmp;
                end
            end

            if (last_in)
                valid_out <= 1'b1;
        end
    end
end

endmodule
