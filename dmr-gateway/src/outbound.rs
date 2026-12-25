//! Single ordered DMRD outbound queue: `voice_task` -> homebrew
//! client.
//!
//! A TX stream must reach the wire as header -> voice bursts ->
//! terminator.  Two separate queues (one per class) let the consumer
//! reorder them, e.g. a terminator overtaking the last voice burst,
//! so every packet goes through one FIFO.  The two classes still get
//! different backpressure policies, enforced on the producer side:
//!
//! * Voice is best-effort: at most `voice_depth` voice packets may be
//!   queued at once; past that, `try_send_voice` fails and the caller
//!   drops the burst.  The receiver fills gaps with silence.
//! * Control (voice LC header, terminator) is never dropped: it does
//!   not count against the voice budget and the FIFO is unbounded.
//!   Its volume is a couple of packets per call, so the unbounded
//!   growth during a consumer stall (reconnect backoff) is negligible.
//!
//! The voice budget is a semaphore whose permit rides along with each
//! queued voice packet and is released when the receiver dequeues
//! (or the queue drops) it, so draining on reconnect frees the budget
//! with no extra bookkeeping.

use std::sync::Arc;

use tokio::sync::OwnedSemaphorePermit;
use tokio::sync::Semaphore;
use tokio::sync::mpsc;

use dmr_wire::dmrd::PACKET_SIZE;

/// One serialized DMRD packet bound for the network, tagged with its
/// backpressure class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outbound {
    /// Voice burst: droppable under backpressure.
    Voice([u8; PACKET_SIZE]),
    /// Call-boundary packet (header, terminator): never dropped.
    Control([u8; PACKET_SIZE]),
}

impl Outbound {
    /// The serialized packet.
    pub fn packet(&self) -> &[u8; PACKET_SIZE] {
        match self {
            Outbound::Voice(pkt) | Outbound::Control(pkt) => pkt,
        }
    }

    /// Short class label for logs.
    pub fn kind(&self) -> &'static str {
        match self {
            Outbound::Voice(_) => "voice",
            Outbound::Control(_) => "control",
        }
    }
}

/// Queue element: the packet plus, for voice, the budget permit that
/// is released when the element is dequeued or dropped.
struct Queued {
    packet: Outbound,
    _voice_permit: Option<OwnedSemaphorePermit>,
}

/// Why `try_send_voice` refused a packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum VoiceSendError {
    #[error("DMRD out voice budget full")]
    Full,
    #[error("DMRD out queue closed")]
    Closed,
}

/// The receiver was dropped; the control packet was not queued.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("DMRD out queue closed")]
pub struct ControlSendError;

/// Producer end, owned by `voice_task`.
pub struct DmrdOutSender {
    tx: mpsc::UnboundedSender<Queued>,
    /// One permit per voice packet that may be queued at once.
    voice_slots: Arc<Semaphore>,
}

/// Consumer end, owned by the homebrew client.
pub struct DmrdOutReceiver {
    rx: mpsc::UnboundedReceiver<Queued>,
}

/// Create the queue with room for `voice_depth` queued voice packets
/// (control packets are not counted).
pub fn channel(voice_depth: usize) -> (DmrdOutSender, DmrdOutReceiver) {
    let (tx, rx) = mpsc::unbounded_channel();
    let sender = DmrdOutSender {
        tx,
        voice_slots: Arc::new(Semaphore::new(voice_depth)),
    };
    (sender, DmrdOutReceiver { rx })
}

impl DmrdOutSender {
    /// Queue a voice burst if the voice budget allows.  Never awaits.
    pub fn try_send_voice(&self, pkt: [u8; PACKET_SIZE]) -> Result<(), VoiceSendError> {
        let permit = Arc::clone(&self.voice_slots)
            .try_acquire_owned()
            .map_err(|_| VoiceSendError::Full)?;
        self.tx
            .send(Queued {
                packet: Outbound::Voice(pkt),
                _voice_permit: Some(permit),
            })
            .map_err(|_| VoiceSendError::Closed)
    }

    /// Queue a call-boundary packet.  Never awaits, never drops.
    pub fn send_control(&self, pkt: [u8; PACKET_SIZE]) -> Result<(), ControlSendError> {
        self.tx
            .send(Queued {
                packet: Outbound::Control(pkt),
                _voice_permit: None,
            })
            .map_err(|_| ControlSendError)
    }
}

impl DmrdOutReceiver {
    /// Next packet in send order; `None` once the sender is dropped
    /// and the queue is empty.
    pub async fn recv(&mut self) -> Option<Outbound> {
        self.rx.recv().await.map(|q| q.packet)
    }

    /// Non-blocking `recv`; `None` if empty or closed.
    pub fn try_recv(&mut self) -> Option<Outbound> {
        self.rx.try_recv().ok().map(|q| q.packet)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEPTH: usize = 2;

    fn pkt(tag: u8) -> [u8; PACKET_SIZE] {
        [tag; PACKET_SIZE]
    }

    #[test]
    fn preserves_fifo_order_across_classes() {
        let (tx, mut rx) = channel(DEPTH);
        tx.send_control(pkt(0)).unwrap();
        tx.try_send_voice(pkt(1)).unwrap();
        tx.send_control(pkt(2)).unwrap();
        assert_eq!(rx.try_recv(), Some(Outbound::Control(pkt(0))));
        assert_eq!(rx.try_recv(), Some(Outbound::Voice(pkt(1))));
        assert_eq!(rx.try_recv(), Some(Outbound::Control(pkt(2))));
        assert_eq!(rx.try_recv(), None);
    }

    #[test]
    fn voice_budget_full_drops_voice_not_control() {
        let (tx, mut rx) = channel(DEPTH);
        for i in 0..DEPTH {
            tx.try_send_voice(pkt(i as u8)).unwrap();
        }
        assert_eq!(tx.try_send_voice(pkt(0xFF)), Err(VoiceSendError::Full));
        tx.send_control(pkt(0xEE)).unwrap();
        // Dequeuing a voice packet frees its budget slot.
        assert!(matches!(rx.try_recv(), Some(Outbound::Voice(_))));
        tx.try_send_voice(pkt(0xDD)).unwrap();
        let rest: Vec<_> = std::iter::from_fn(|| rx.try_recv()).collect();
        assert_eq!(
            rest,
            [
                Outbound::Voice(pkt(1)),
                Outbound::Control(pkt(0xEE)),
                Outbound::Voice(pkt(0xDD)),
            ]
        );
    }

    #[test]
    fn drain_frees_voice_budget() {
        let (tx, mut rx) = channel(DEPTH);
        for i in 0..DEPTH {
            tx.try_send_voice(pkt(i as u8)).unwrap();
        }
        while rx.try_recv().is_some() {}
        for i in 0..DEPTH {
            tx.try_send_voice(pkt(i as u8)).unwrap();
        }
    }

    #[test]
    fn closed_receiver_reports_closed() {
        let (tx, rx) = channel(DEPTH);
        drop(rx);
        assert_eq!(tx.try_send_voice(pkt(0)), Err(VoiceSendError::Closed));
        assert_eq!(tx.send_control(pkt(0)), Err(ControlSendError));
    }
}
