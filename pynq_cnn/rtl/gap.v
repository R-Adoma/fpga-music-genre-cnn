/*
 * gap.v
 * -----
 * Global Average Pooling for Conv3 output.
 *
 * Input  : 14×14 = 196 pixels, 64 channels × 12-bit non-negative, pixel-serial.
 *          One packed word (64×12 = 768-bit bus) per valid_in pulse.
 * Output : 64 channel averages, 12-bit each, packed on a single valid_out pulse.
 *
 * Division by 196
 * ---------------
 * 196 is not a power of 2. Fixed-point approximation:
 *   avg ≈ sum × 42 >> 13   (42/8192 vs 1/196 → error < 0.5%)
 * Accumulator: max = 196 × 2047 = 401,212 → 19-bit; use 20-bit.
 * After ×42: max = 16,850,904 → 25-bit; result >> 13 → 12-bit output.
 */

module gap #(
    parameter IN_W    = 14,
    parameter IN_H    = 14,
    parameter IN_CH   = 64,
    parameter DATA_W  = 12,
    parameter ACC_W   = 20     // ceil(log2(IN_W*IN_H * (2**DATA_W - 1))) = 19, use 20
)(
    input  wire                       clk,
    input  wire                       rst_n,

    input  wire                       valid_in,
    input  wire [IN_CH*DATA_W-1:0]    data_in,    // 64ch × 12-bit from conv3_pool

    output reg  [IN_CH*DATA_W-1:0]    data_out,   // 64ch × 12-bit averages
    output reg                        valid_out
);

localparam TOTAL_PIX = IN_W * IN_H;   // 196

reg [ACC_W-1:0]   acc [0:IN_CH-1];
reg [7:0]         pix_cnt;            // 0..195 (196 < 256)

integer ch;
reg [ACC_W+6-1:0] scaled;             // ACC_W + 6 bits for ×42

always @(posedge clk) begin
    if (!rst_n) begin
        pix_cnt   <= 8'd0;
        valid_out <= 1'b0;
        data_out  <= {(IN_CH*DATA_W){1'b0}};
        for (ch = 0; ch < IN_CH; ch = ch + 1)
            acc[ch] <= {ACC_W{1'b0}};
    end else begin
        valid_out <= 1'b0;

        if (valid_in) begin
            // Accumulate all channels in parallel.
            for (ch = 0; ch < IN_CH; ch = ch + 1)
                acc[ch] <= acc[ch] + data_in[ch*DATA_W +: DATA_W];

            if (pix_cnt == TOTAL_PIX - 1) begin
                // Last pixel: compute averages and output.
                for (ch = 0; ch < IN_CH; ch = ch + 1) begin
                    // acc after this cycle = acc[ch] + current pixel
                    scaled = (acc[ch] + data_in[ch*DATA_W +: DATA_W]) * 7'd42;
                    data_out[ch*DATA_W +: DATA_W] <= scaled[ACC_W+6-1 : 13];
                end
                valid_out <= 1'b1;
                pix_cnt   <= 8'd0;
                // Reset accumulators for next frame.
                for (ch = 0; ch < IN_CH; ch = ch + 1)
                    acc[ch] <= {ACC_W{1'b0}};
            end else begin
                pix_cnt <= pix_cnt + 8'd1;
            end
        end
    end
end

endmodule
