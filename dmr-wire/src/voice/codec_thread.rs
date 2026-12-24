//! Dedicated OS thread that owns the `Codec`.
//!
//! Encode / decode can block for a whole backend timeout (ThumbDV
//! serial read, AMBEserver UDP round-trip), so they never run on a
//! tokio worker.  `voice_task` posts jobs over a FIFO channel and
//! awaits a oneshot reply; the thread runs them one at a time, so
//! codec calls stay strictly ordered with no lock.
//!
//! A panicking job kills the thread (the codec's protocol / predictor
//! state is suspect).  Every later request then fails with
//! `CodecGone`, which the caller treats as fatal.

use std::sync::mpsc;
use std::thread;

use ambe::Codec;
use tokio::sync::oneshot;

/// Name of the worker thread, for panic messages and `top -H`.
const THREAD_NAME: &str = "codec";

/// One unit of work for the codec thread.
type Job = Box<dyn FnOnce(&mut Codec) + Send>;

/// The codec thread has exited: a job panicked.
#[derive(Debug)]
pub(crate) struct CodecGone;

/// Handle to the codec thread.  Dropping it closes the job channel;
/// the thread finishes its queued jobs, drops the codec and exits.
/// The thread is detached so a backend stuck in I/O cannot hold up
/// the caller's exit.
pub(crate) struct CodecThread {
    jobs: mpsc::Sender<Job>,
}

impl CodecThread {
    pub(crate) fn spawn(mut codec: Codec) -> Self {
        let (jobs, rx) = mpsc::channel::<Job>();
        thread::Builder::new()
            .name(THREAD_NAME.into())
            .spawn(move || {
                for job in rx {
                    job(&mut codec);
                }
            })
            .expect("spawn codec thread");
        Self { jobs }
    }

    /// Queue `op` without waiting for it.  Later jobs run after it.
    pub(crate) fn post(
        &self,
        op: impl FnOnce(&mut Codec) + Send + 'static,
    ) -> Result<(), CodecGone> {
        self.jobs.send(Box::new(op)).map_err(|_| CodecGone)
    }

    /// Queue `op` and await its result.
    pub(crate) async fn call<T: Send + 'static>(
        &self,
        op: impl FnOnce(&mut Codec) -> T + Send + 'static,
    ) -> Result<T, CodecGone> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.post(move |codec| {
            // Receiver gone = caller stopped waiting; nothing to do.
            let _ = reply_tx.send(op(codec));
        })?;
        // A panic in `op` drops `reply_tx` during unwind.
        reply_rx.await.map_err(|_| CodecGone)
    }
}
