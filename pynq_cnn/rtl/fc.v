/*
 * fc.v
 * ----
 * Fully-connected layer: 64 inputs → 10 outputs.
 *
 * Input  : 64-channel GAP result, 12-bit per channel, all in one valid_in pulse.
 * Output : 10 logits, 20-bit signed each, one valid_out pulse.
 *
 * Fixed-point convention (matches conv layers):
 *   Inputs  : 12-bit non-negative from GAP
 *   Weights : 8-bit signed Q1.7 from fc_weights.mem
 *   Biases  : 8-bit signed Q1.7 from fc_biases.mem
 *   Output  : (acc + bias<<FRAC_BITS) >>> FRAC_BITS, kept as 20-bit signed
 *
 * Implementation: serial over 64 input channels, 10 output MACs in parallel.
 *   Cycle 0..63 : multiply gap[ic] × weight[oc,ic] for all oc, accumulate.
 *   After cycle 63 : add bias, right-shift, assert valid_out.
 *
 */

module fc #(
    parameter IN_CH       = 64,
    parameter OUT_CH      = 10,
    parameter DATA_W      = 12,
    parameter FRAC_BITS   = 7,
    parameter ACC_BITS    = 26,   // 64 × 2047 × 127 < 2^24; 26-bit gives headroom
    parameter OUT_BITS    = 20,
    parameter WEIGHT_FILE = "fc_weights.mem",
    parameter BIAS_FILE   = "fc_biases.mem"
)(
    input  wire                        clk,
    input  wire                        rst_n,

    input  wire                        valid_in,
    input  wire [IN_CH*DATA_W-1:0]     data_in,    // 64ch × 12-bit from gap

    output reg  [OUT_CH*OUT_BITS-1:0]  data_out,   // 10 × 20-bit signed logits
    output reg                         valid_out
);

reg signed [7:0] weight [0:OUT_CH*IN_CH-1];
reg signed [7:0] biasmem [0:OUT_CH-1];

initial begin
    $readmemh(WEIGHT_FILE, weight);
    $readmemh(BIAS_FILE,   biasmem);
end

// Latch all IN_CH GAP values on valid_in so we can serialize over them.
reg [DATA_W-1:0]  gap_latch [0:IN_CH-1];

reg signed [ACC_BITS-1:0] acc    [0:OUT_CH-1];
reg signed [ACC_BITS-1:0] prod   [0:OUT_CH-1];   // per-output-channel product
reg [$clog2(IN_CH)-1:0]   ic_cnt;
reg                        busy;

integer oc, ic;
reg signed [ACC_BITS-1:0] biased;
reg signed [ACC_BITS-1:0] shifted;

always @(posedge clk) begin
    if (!rst_n) begin
        busy      <= 1'b0;
        valid_out <= 1'b0;
        ic_cnt    <= {$clog2(IN_CH){1'b0}};
        data_out  <= {(OUT_CH*OUT_BITS){1'b0}};
        for (oc = 0; oc < OUT_CH; oc = oc + 1) begin
            acc[oc]  <= {ACC_BITS{1'b0}};
            prod[oc] <= {ACC_BITS{1'b0}};
        end
    end else begin
        valid_out <= 1'b0;

        if (valid_in && !busy) begin
            // Latch inputs and start serial MAC.
            for (ic = 0; ic < IN_CH; ic = ic + 1)
                gap_latch[ic] <= data_in[ic*DATA_W +: DATA_W];
            for (oc = 0; oc < OUT_CH; oc = oc + 1)
                acc[oc] <= {ACC_BITS{1'b0}};
            ic_cnt <= {$clog2(IN_CH){1'b0}};
            busy   <= 1'b1;
        end

        if (busy) begin
            // Compute one product per output channel for the current input channel.
            for (oc = 0; oc < OUT_CH; oc = oc + 1) begin
                prod[oc] = {{(ACC_BITS-DATA_W){1'b0}}, gap_latch[ic_cnt]} *
                           {{(ACC_BITS-8){weight[oc*IN_CH + ic_cnt][7]}},
                            weight[oc*IN_CH + ic_cnt]};
                acc[oc] <= acc[oc] + prod[oc];
            end

            if (ic_cnt == IN_CH - 1) begin
                // Last input: acc[oc] + prod[oc] = complete sum (prod not yet registered).
                for (oc = 0; oc < OUT_CH; oc = oc + 1) begin
                    biased  = acc[oc] + prod[oc] +
                              ({{(ACC_BITS-8){biasmem[oc][7]}}, biasmem[oc]} <<< FRAC_BITS);
                    shifted = $signed(biased) >>> FRAC_BITS;
                    data_out[oc*OUT_BITS +: OUT_BITS] <= shifted[OUT_BITS-1:0];
                end
                valid_out <= 1'b1;
                busy      <= 1'b0;
            end else begin
                ic_cnt <= ic_cnt + 1'b1;
            end
        end
    end
end

endmodule
