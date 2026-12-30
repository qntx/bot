// Ported from earendil-works/pi packages/coding-agent/src/core/session-manager.ts (MIT).
//! `getTree`: the session entries as a forest, with resolved labels
//! (`sm.ts` L1532–1574). Flat arena, no recursion.

#![expect(
    clippy::indexing_slicing,
    reason = "arena indices are valid by construction: every index comes from the same nodes vector"
)]

use std::collections::HashMap;

use crate::entry::Entry;
use crate::js::date_value;
use crate::session::Session;

/// The session as a tree. Nodes are stored flat; children and roots are
/// indices into [`SessionTree::nodes`].
pub struct SessionTree<'a> {
    nodes: Vec<TreeNode<'a>>,
    roots: Vec<usize>,
}

impl<'a> SessionTree<'a> {
    /// Root node indices in file order.
    #[must_use]
    pub fn roots(&self) -> &[usize] {
        &self.roots
    }

    /// All nodes in file order.
    #[must_use]
    pub fn nodes(&self) -> &[TreeNode<'a>] {
        &self.nodes
    }

    /// One node by index.
    #[must_use]
    pub fn node(&self, index: usize) -> Option<&TreeNode<'a>> {
        self.nodes.get(index)
    }

    /// Build the tree over the session's entries.
    ///
    /// One node per entry with a string id, in file order — a deviation from
    /// upstream, which maps duplicate ids to the last node, which then
    /// appears twice while the earlier entry drops out. A node is a root
    /// when `parentId` is null/missing/non-string, equals its own id, or
    /// names no node (orphan); otherwise it is a child of the node of the
    /// last entry with that id. Children sort by `date_value(timestamp)`
    /// ascending with V8's comparator semantics.
    #[must_use]
    pub(crate) fn build(session: &'a Session) -> Self {
        let entries: Vec<&'a Entry> = session.entries().collect();
        let mut nodes: Vec<TreeNode<'a>> = Vec::new();
        // Id to node index; the last occurrence wins.
        let mut by_id: HashMap<&str, usize> = HashMap::new();
        for entry in entries {
            let Some(id) = entry.id() else {
                continue;
            };
            let index = nodes.len();
            nodes.push(TreeNode {
                entry,
                children: Vec::new(),
                label: session.label(id),
                label_timestamp: session.label_timestamp(id),
            });
            by_id.insert(id, index);
        }
        let mut roots: Vec<usize> = Vec::new();
        let mut children_of: Vec<Vec<usize>> = Vec::from_fn(nodes.len(), |_| Vec::new());
        for (index, node) in nodes.iter().enumerate() {
            let parent = node.entry.parent_id();
            let self_id = node.entry.id();
            let parent_index = match parent {
                Some(parent) if !parent.is_empty() && Some(parent) != self_id => {
                    by_id.get(parent).copied()
                }
                _ => None,
            };
            match parent_index {
                Some(p) => children_of[p].push(index),
                None => roots.push(index),
            }
        }
        // Iterative traversal: sort each node's children by timestamp.
        for (index, node) in nodes.iter_mut().enumerate() {
            node.children = std::mem::take(&mut children_of[index]);
        }
        let mut stack: Vec<usize> = roots.clone();
        while let Some(index) = stack.pop() {
            let mut children = std::mem::take(&mut nodes[index].children);
            sort_by_timestamp(&mut children, &nodes);
            for child in &children {
                stack.push(*child);
            }
            nodes[index].children = children;
        }
        Self { nodes, roots }
    }
}

/// One tree node: the entry, its children (node indices), and its resolved label.
#[non_exhaustive]
pub struct TreeNode<'a> {
    /// The entry this node wraps.
    pub entry: &'a Entry,
    /// Child node indices, sorted by entry timestamp ascending.
    pub children: Vec<usize>,
    /// The resolved label, if any.
    pub label: Option<&'a str>,
    /// Timestamp of the latest label change, if any.
    pub label_timestamp: Option<&'a str>,
}

impl std::fmt::Debug for TreeNode<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TreeNode")
            .field("entry", &self.entry.id())
            .field("children", &self.children)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for SessionTree<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionTree")
            .field("roots", &self.roots)
            .field("nodes", &self.nodes.len())
            .finish_non_exhaustive()
    }
}

/// Timestamp key of a node: `new Date(entry.timestamp).getTime()`; `None` is NaN.
fn key(nodes: &[TreeNode<'_>], index: usize) -> Option<i64> {
    nodes
        .get(index)
        .and_then(|node| node.entry.as_map().get("timestamp"))
        .and_then(date_value)
}

/// `a - b` with NaN comparing equal, as V8's comparator.
fn compare(a: Option<i64>, b: Option<i64>) -> std::cmp::Ordering {
    match (a, b) {
        (Some(a), Some(b)) => a.cmp(&b),
        _ => std::cmp::Ordering::Equal,
    }
}

/// V8's short-array sort (`ArrayTimSort` for length < 64): count the initial
/// run — a strictly descending run is reversed — then binary insertion sort
/// the rest. Stable, and total-order-safe even with NaN keys.
fn sort_by_timestamp(indices: &mut [usize], nodes: &[TreeNode<'_>]) {
    if indices.len() < 2 {
        return;
    }
    // Count the initial run.
    let mut run = 1;
    let descending =
        compare(key(nodes, indices[0]), key(nodes, indices[1])) == std::cmp::Ordering::Greater;
    while run < indices.len() {
        let ordering = compare(key(nodes, indices[run - 1]), key(nodes, indices[run]));
        let continues = if descending {
            ordering == std::cmp::Ordering::Greater
        } else {
            ordering != std::cmp::Ordering::Greater
        };
        if !continues {
            break;
        }
        run += 1;
    }
    if descending && run > 1 {
        indices[..run].reverse();
    }
    // Binary insertion sort of the remainder.
    for start in run..indices.len() {
        let element = indices[start];
        let mut low = 0;
        let mut high = start;
        while low < high {
            let mid = low.midpoint(high);
            if compare(key(nodes, element), key(nodes, indices[mid])) == std::cmp::Ordering::Less {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        indices.copy_within(low..start, low + 1);
        indices[low] = element;
    }
}
