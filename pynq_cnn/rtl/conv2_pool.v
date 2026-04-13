/*
 * conv2_pool.v
 * ------------
 * Fused ReLU + 2×2 MaxPool (stride 2) for Conv2.
 *
 * Input  : 61×61 feature map, 32 channels × 12-bit signed, pixel-serial.
 *          One packed word (32×12 = 384-bit bus) per valid_in pulse.
 * Output : 30×30 feature map, 32 channels × 12-bit (non-negative after ReLU),
 *          one packed word per valid_out pulse.
 *
 * 61 is odd so the last column of the 61-wide input has no pair;
 * MaxPool stride 2 produces floor(61/2) = 30 output columns.
 * Unpaired column 60 is never consumed (valid_out only fires at odd col).
 *
 */

module conv2_pool #(
    parameter IN_W   = 61,
    parameter IN_H   = 61,
    parameter OUT_CH = 32,
    parameter DATA_W = 12
)(
    input  wire clk,
    input  wire rst_n,
    input  wire valid_in,
    input  wire [OUT_CH*DATA_W-1:0] data_in,

    output reg  [OUT_CH*DATA_W-1:0] data_out,
    output reg                      valid_out
);

reg [OUT_CH*DATA_W-1:0] lbuf [0:IN_W-1];
reg [OUT_CH*DATA_W-1:0] prev_pix;

reg [6:0] col_cnt;
reg [6:0] row_cnt;

wire signed [DATA_W-1:0] din [0:OUT_CH-1];
genvar g;
generate
    for (g = 0; g < OUT_CH; g = g + 1)
        assign din[g] = $signed(data_in[g*DATA_W +: DATA_W]);
endgenerate

integer ch;
reg signed [DATA_W-1:0] v_a, v_b, v_c, v_d, vmax;
reg [OUT_CH*DATA_W-1:0] out_next;

always @(posedge clk) begin
    if (!rst_n) begin
        col_cnt   <= 7'd0;
        row_cnt   <= 7'd0;
        valid_out <= 1'b0;
        data_out  <= {(OUT_CH*DATA_W){1'b0}};
        prev_pix  <= {(OUT_CH*DATA_W){1'b0}};
    end else if (valid_in) begin

        valid_out <= 1'b0;

        if (row_cnt[0] == 1'b0) begin
            lbuf[col_cnt] <= data_in;

        end else begin
            if (col_cnt[0] == 1'b0) begin
                prev_pix <= data_in;

            end else begin
                for (ch = 0; ch < OUT_CH; ch = ch + 1) begin
                    v_a = $signed(lbuf[col_cnt - 7'd1][ch*DATA_W +: DATA_W]);
                    v_b = $signed(lbuf[col_cnt       ][ch*DATA_W +: DATA_W]);
                    v_c = $signed(prev_pix            [ch*DATA_W +: DATA_W]);
                    v_d = din[ch];

                    if (v_a[DATA_W-1]) v_a = {DATA_W{1'b0}};
                    if (v_b[DATA_W-1]) v_b = {DATA_W{1'b0}};
                    if (v_c[DATA_W-1]) v_c = {DATA_W{1'b0}};
                    if (v_d[DATA_W-1]) v_d = {DATA_W{1'b0}};

                    vmax = v_a;
                    if ($signed(v_b) > $signed(vmax)) vmax = v_b;
                    if ($signed(v_c) > $signed(vmax)) vmax = v_c;
                    if ($signed(v_d) > $signed(vmax)) vmax = v_d;

                    out_next[ch*DATA_W +: DATA_W] = vmax;
                end

                data_out  <= out_next;
                valid_out <= 1'b1;
            end
        end

        if (col_cnt == IN_W - 1) begin
            col_cnt <= 7'd0;
            row_cnt <= (row_cnt == IN_H - 1) ? 7'd0 : row_cnt + 7'd1;
        end else begin
            col_cnt <= col_cnt + 7'd1;
        end

    end else begin
        valid_out <= 1'b0;
    end
end

endmodule
