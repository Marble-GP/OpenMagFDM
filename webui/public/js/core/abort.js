// Abortable waiting.

export function createAbortError(message) {
    const error = new Error(message);
    error.name = 'AbortError';
    return error;
}

export function awaitWithAbortSignal(promise, signal, message = 'Request superseded') {
    if (!signal) return promise;
    if (signal.aborted) return Promise.reject(createAbortError(message));
    return new Promise((resolve, reject) => {
        const onAbort = () => reject(createAbortError(message));
        signal.addEventListener('abort', onAbort, { once: true });
        promise.then(
            value => {
                signal.removeEventListener('abort', onAbort);
                resolve(value);
            },
            error => {
                signal.removeEventListener('abort', onAbort);
                reject(error);
            }
        );
    });
}
