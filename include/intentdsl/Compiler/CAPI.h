#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct IntentResult IntentResult;

// Both inputs are borrowed. Output bytes and the JSON report stay valid
// until intent_destroy_result. A failure carries an error in the report.
IntentResult *intent_compile(const void *source, size_t length,
                             const char *request);
// Plan compatible kernel modules in one already bound host program.
IntentResult *intent_plan_program(const char *request);
IntentResult *intent_describe(void);
IntentResult *intent_probe_dependencies(const char *backend);
const char *intent_report(const IntentResult *result);
const void *intent_output(const IntentResult *result, size_t *length);
void intent_destroy_result(IntentResult *result);

#ifdef __cplusplus
}
#endif
