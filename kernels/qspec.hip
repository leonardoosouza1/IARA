// qspec.hip — Decode step for several tokens at once, for speculative decoding: one known
// token and K - 1 guesses. See step_body in qinfer.h.
#include "qinfer.h"

QI_STEPS(qv_step_k, QSET(QT_Q4K) | QSET(QT_Q6K), 4)
QI_STEPS(qv_step_q4_0, QSET(QT_Q4_0), 4)
QI_STEPS(qv_step_q8_0, QSET(QT_Q8_0), 4)
QI_STEPS(qv_step_bf16, QSET(QT_BF16), 4)
QI_STEPS(qv_step_k5, QSET(QT_Q5K) | QSET(QT_Q6K), 4)
QI_STEPS(qv_step_k456, QSET(QT_Q4K) | QSET(QT_Q5K) | QSET(QT_Q6K), 4)
QI_STEPS(qv_step_mix, QSET(QT_Q4K) | QSET(QT_Q6K) | QSET(QT_Q5_0) | QSET(QT_Q8_0), 4)
QI_STEPS(qv_step_any, QSET_ANY, 4)

// Batched decode of up to 4 sequences in one launch (`decode_batch` with the fused rows option).
QI_ROWS_STEPS(qv_rows_step_k, QSET(QT_Q4K) | QSET(QT_Q6K), 4)
QI_ROWS_STEPS(qv_rows_step_q4_0, QSET(QT_Q4_0), 4)
QI_ROWS_STEPS(qv_rows_step_q8_0, QSET(QT_Q8_0), 4)
QI_ROWS_STEPS(qv_rows_step_bf16, QSET(QT_BF16), 4)
QI_ROWS_STEPS(qv_rows_step_k5, QSET(QT_Q5K) | QSET(QT_Q6K), 4)
QI_ROWS_STEPS(qv_rows_step_k456, QSET(QT_Q4K) | QSET(QT_Q5K) | QSET(QT_Q6K), 4)
QI_ROWS_STEPS(qv_rows_step_mix, QSET(QT_Q4K) | QSET(QT_Q6K) | QSET(QT_Q5_0) | QSET(QT_Q8_0), 4)
QI_ROWS_STEPS(qv_rows_step_any, QSET_ANY, 4)
