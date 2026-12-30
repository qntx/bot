// Ported from earendil-works/pi packages/agent/src/agent.ts (MIT).
//! Pending steering and follow-up message queues.

use crate::config::QueueMode;
use crate::message::AgentMessage;

#[derive(Debug)]
pub(crate) struct PendingMessageQueue {
    messages: Vec<AgentMessage>,
    mode: QueueMode,
}

impl PendingMessageQueue {
    pub(crate) const fn new(mode: QueueMode) -> Self {
        Self {
            messages: Vec::new(),
            mode,
        }
    }
    pub(crate) const fn mode(&self) -> QueueMode {
        self.mode
    }
    pub(crate) const fn set_mode(&mut self, mode: QueueMode) {
        self.mode = mode;
    }
    pub(crate) fn enqueue(&mut self, message: AgentMessage) {
        self.messages.push(message);
    }
    pub(crate) const fn len(&self) -> usize {
        self.messages.len()
    }
    pub(crate) fn peek(&self) -> Vec<AgentMessage> {
        match self.mode {
            QueueMode::All => self.messages.clone(),
            QueueMode::OneAtATime => self.messages.first().cloned().into_iter().collect(),
        }
    }
    pub(crate) fn drain(&mut self) -> Vec<AgentMessage> {
        let count = match self.mode {
            QueueMode::All => self.messages.len(),
            QueueMode::OneAtATime => usize::from(!self.messages.is_empty()),
        };
        self.messages.drain(..count).collect()
    }
    pub(crate) fn requeue_front(&mut self, batch: Vec<AgentMessage>) {
        let mut messages = batch;
        messages.append(&mut self.messages);
        self.messages = messages;
    }
    pub(crate) fn take_all(&mut self) -> Vec<AgentMessage> {
        std::mem::take(&mut self.messages)
    }
    pub(crate) fn clear(&mut self) {
        self.messages.clear();
    }
}

#[cfg(test)]
mod tests {
    use ovo_ai::types::message::UserMessage;

    use super::*;

    fn message(text: &str) -> AgentMessage {
        AgentMessage::User(UserMessage {
            content: ovo_ai::types::content::TextOrBlocksWithImages::Text(text.to_owned()),
            timestamp: 0,
        })
    }

    #[test]
    fn one_at_a_time_drains_one() {
        let mut queue = PendingMessageQueue::new(QueueMode::OneAtATime);
        queue.enqueue(message("a"));
        queue.enqueue(message("b"));
        assert_eq!(queue.peek().len(), 1);
        assert_eq!(queue.drain().len(), 1);
        assert_eq!(queue.drain().len(), 1);
        assert_eq!(queue.len(), 0);
    }

    #[test]
    fn all_drains_all() {
        let mut queue = PendingMessageQueue::new(QueueMode::All);
        queue.enqueue(message("a"));
        queue.enqueue(message("b"));
        assert_eq!(queue.drain().len(), 2);
    }
}
