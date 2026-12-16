#include "abstract/queue.hpp"
#include "helpers.hpp"
#include "stream-triggering.h"

extern "C" {

int MPIS_Queue_free(MPIS_Queue* queue)
{
    MPIS_BINDING_ENTER

    if (is_null_queue(queue))
    {
        Print::out("Not freeing null queue.");
        return MPIS_SUCCESS;
    }

    if (ACTIVE_QUEUE == *queue)
    {
        ACTIVE_QUEUE = MPIS_QUEUE_NULL;
    }

    Queue* the_queue = (Queue*)(*queue);
    delete the_queue;

    *queue = MPIS_QUEUE_NULL;

    MPIS_BINDING_EXIT
    return MPIS_SUCCESS;
}
}