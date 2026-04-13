/*
 * conv1_buf.v
 * -----------
 * Line buffer for Conv1: extracts a 3x3 sliding window from a pixel-serial
 * 128x128 input stream (1 channel, 8-bit unsigned pixels).
 *
 * One pixel arrives per clock cycle when valid_in is high.
 * Pixels arrive row-by-row, left-to-right.
 *
 * When a complete 3x3 window is available, valid_out pulses high for one
 * cycle and w00..w22 hold the window values:
 *
 *   w00 w01 w02   <- oldest row (top)
 *   w10 w11 w12
 *   w20 w21 w22   <- newest row (bottom), w22 = most recent pixel
 *
 * Window dimensions: input 128x128 -> 126x126 valid positions (no padding).
 *
 */

module conv1_buf #(
    parameter IMG_W = 128,
    parameter IMG_H = 128
)(
    input  wire       clk,
    input  wire       rst_n,
    input  wire       valid_in,      // one pixel per cycle
    input  wire [7:0] pixel_in,      // 8-bit unsigned pixel

    // 3x3 window outputs, registered
    output reg  [7:0] w00, w01, w02,
    output reg  [7:0] w10, w11, w12,
    output reg  [7:0] w20, w21, w22,
    output reg        valid_out
);

// Line buf
// lb0 provides a 1-row (128-pixel) delay.
// lb1 provides a 2-row (256-pixel) delay, fed by the lb0 read output.
reg [7:0] lb0 [0:IMG_W-1];
reg [7:0] lb1 [0:IMG_W-1];
reg [6:0] ptr;                      

// Combinational reads (synthesise to BRAM read port)
wire [7:0] lb0_rd = lb0[ptr];        // pixel(row-1, col)
wire [7:0] lb1_rd = lb1[ptr];        // pixel(row-2, col)

// Column shift registers 
// sr_X[0] = 1 cycle ago, sr_X[1] = 2 cycles ago
reg [7:0] sr_row2 [0:1];             // current row
reg [7:0] sr_row1 [0:1];             // 1 row back
reg [7:0] sr_row0 [0:1];             // 2 rows back

// Pixel counter — tracks position within the image
reg [6:0] col_cnt;
reg [6:0] row_cnt;

// Main logic
integer i;

always @(posedge clk) begin
    if (!rst_n) begin
        ptr       <= 7'd0;
        col_cnt   <= 7'd0;
        row_cnt   <= 7'd0;
        valid_out <= 1'b0;
        for (i = 0; i < IMG_W; i = i + 1) begin
            lb0[i] = 8'd0;
            lb1[i] = 8'd0;
        end
    end else if (valid_in) begin

        // Line buffer update
        // lb1 is written with the current lb0 read value (pixel(row-1,col))
        // so that 128 cycles later it serves as pixel(row-2,col).
        lb0[ptr] <= pixel_in;
        lb1[ptr] <= lb0_rd;

        // Column shift registers
        sr_row0[1] <= sr_row0[0];   sr_row0[0] <= lb1_rd;
        sr_row1[1] <= sr_row1[0];   sr_row1[0] <= lb0_rd;
        sr_row2[1] <= sr_row2[0];   sr_row2[0] <= pixel_in;

        // Register window outputs — all aligned to the same pipeline stage.
        //
        // At the cycle pixel(r,c) arrives:
        //   lb0_rd        = pixel(r-1, c)
        //   lb1_rd        = pixel(r-2, c)
        //   sr_rowX[0]    = rowX col c-1  (set previous cycle)
        //   sr_rowX[1]    = rowX col c-2  (set two cycles ago)
        //
        // Outputs are registered 1 cycle after the triggering pixel, and
        // valid_out is also registered 1 cycle later, so they are aligned.
        w00 <= sr_row0[1];   w01 <= sr_row0[0];   w02 <= lb1_rd;
        w10 <= sr_row1[1];   w11 <= sr_row1[0];   w12 <= lb0_rd;
        w20 <= sr_row2[1];   w21 <= sr_row2[0];   w22 <= pixel_in;

        // Advance pointer and counters
        ptr <= ptr + 7'd1;    // wraps at 128 automatically (7-bit)

        if (col_cnt == IMG_W - 1) begin
            col_cnt <= 7'd0;
            if (row_cnt == IMG_H - 1)
                row_cnt <= 7'd0;
            else
                row_cnt <= row_cnt + 7'd1;
        end else begin
            col_cnt <= col_cnt + 7'd1;
        end

        // Valid: a complete 3x3 window exists when we have seen at least
        // 2 full rows (row_cnt >= 2) and are at least 2 columns in
        // (col_cnt >= 2).  The 1-cycle register delay is absorbed here
        valid_out <= (row_cnt >= 7'd2) && (col_cnt >= 7'd2);

    end else begin
        valid_out <= 1'b0;
    end
end

endmodule
