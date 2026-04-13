/*
 * argmax.v
 * --------
 * Finds the index of the maximum logit from the FC layer.
 *
 * Input  : 10 × 20-bit signed logits, packed, one valid_in pulse.
 * Output : 4-bit genre index (0..9), one valid_out pulse.
 */

module argmax #(
    parameter NUM_CL  = 10,
    parameter DATA_W  = 20
)(
    input  wire                      clk,
    input  wire                      rst_n,

    input  wire                      valid_in,
    input  wire [NUM_CL*DATA_W-1:0]  data_in,   // 10 × 20-bit signed logits

    output reg  [3:0]                genre_out, // winning class index 0..9
    output reg                       valid_out
);

integer i;
reg signed [DATA_W-1:0] cur_max;
reg signed [DATA_W-1:0] cur_val;

always @(posedge clk) begin
    if (!rst_n) begin
        genre_out <= 4'd0;
        valid_out <= 1'b0;
    end else begin
        valid_out <= 1'b0;

        if (valid_in) begin
            cur_max = $signed(data_in[DATA_W-1:0]);  // initialise with class 0
            genre_out <= 4'd0;

            for (i = 1; i < NUM_CL; i = i + 1) begin
                cur_val = $signed(data_in[i*DATA_W +: DATA_W]);
                if (cur_val > cur_max) begin
                    cur_max   = cur_val;
                    genre_out <= i[3:0];
                end
            end

            valid_out <= 1'b1;
        end
    end
end

endmodule
