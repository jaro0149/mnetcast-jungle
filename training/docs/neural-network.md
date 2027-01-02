# Neural network architecture

`ActionValueNetwork` looks at the state of a multicast network and gives every action a score. The agent carries out the
action with the highest one. This document explains how the network gets from a state to the scores, and why it is built this
way. The [README](../README.md#network) shows how to call it, and describes [the graph](../README.md#graphs) that it gets.

The code is in `src/mnetcast_training/model/`: `encoder.py` has the graph layers, and `network.py` everything after them.

Sizes are those of the default settings (`MODEL__HIDDEN_SIZE` 64, `MODEL__LAYERS` 3, `MODEL__ATTENTION_HEADS` 4). Examples use a
network of 50 routers and 3 streams. **Scores, features and weights in the examples are invented**; a new network has random
weights, so its scores mean nothing until it is trained.

- [Whole network](#whole-network)
- [Input](#input)
- [Inside a graph layer](#inside-a-graph-layer)
- [Summary](#summary)
- [Scores](#scores)
- [Why any topology fits](#why-any-topology-fits)
- [Several states at once](#several-states-at-once)
- [Size](#size)
- [Building blocks](#building-blocks): Linear, LayerNorm, GELU

## Whole network

```mermaid
flowchart TD
    routers["<b>Routers</b><br/>17 numbers each"]:::input
    streams["<b>Streams</b><br/>15 numbers each"]:::input
    edges["<b>Edges</b><br/>who is connected, and link,<br/>tree and receiver features"]:::input
    global["<b>Network-wide features</b><br/>12 numbers"]:::input
    actions["<b>Allowed actions</b><br/>type, nodes, argument, distances"]:::input

    linear_routers["<b>Linear (routers)</b><br/>17 → 64"]
    linear_streams["<b>Linear (streams)</b><br/>15 → 64"]
    layer1["<b>Graph layer 1</b><br/>64 per node"]
    layer2["<b>Graph layer 2</b><br/>64 per node"]
    layer3["<b>Graph layer 3</b><br/>64 per node"]
    norm["<b>LayerNorm</b><br/>final embeddings, 64 per node"]
    averages["<b>Averages</b><br/>64 routers + 64 streams"]
    summary["<b>Summary</b><br/>140 → 64"]
    value["<b>Value of doing nothing</b><br/>64 → 64 → 1"]:::head
    advantage["<b>Advantage of each action</b><br/>7 small networks, one per type"]:::head
    score["<b>Score per action</b><br/>value + advantage"]:::output
    best["<b>Best action</b><br/>highest score"]:::output

    routers --> linear_routers --> layer1
    streams --> linear_streams --> layer1
    layer1 --> layer2 --> layer3 --> norm
    edges --> layer1 & layer2 & layer3
    norm --> averages
    averages -- "128" --> summary
    global -- "12" --> summary
    summary --> value
    summary -- "64" --> advantage
    norm -- "touched nodes" --> advantage
    actions --> advantage
    value --> score
    advantage --> score
    score --> best

    classDef input fill:#dbeafe,stroke:#2563eb,color:#111827
    classDef head fill:#fef3c7,stroke:#d97706,color:#111827
    classDef output fill:#dcfce7,stroke:#16a34a,color:#111827
```

1. **Input.** Every router and every stream becomes an *embedding*: 64 numbers that describe it.
2. **Graph layers.** Nodes that are connected exchange messages, so an embedding also comes to describe the surroundings.
3. **Summary.** Averages turn any number of nodes into 64 numbers about the whole state.
4. **Scores.** Every action is judged from the summary, the nodes it touches and its own values.

## Input

Routers, streams and edges are separate tables with a row for each of them, so nothing is
padded or cut off, and 50 routers with 3 streams are simply:

| Table | Shape | Contents |
|---|---|---|
| Routers | 50 × 17 | load, tables, configuration, viewers, number of links |
| Streams | 3 × 15 | bandwidth, viewers, loss, delay, the kind of tree |
| Edges, a table per type | number of edges × features | the two rows that each edge connects, and what it is like |
| Network-wide features | 1 × 12 | extremes and totals, such as the highest link utilization |

Several states can be [scored together](#several-states-at-once). The names of all columns are in `src/mnetcast_training/graph/schema.py`.

A [Linear](#linear) step turns the 17 numbers of a router into 64, and another one the 15 of a stream. Both kinds of
nodes then have the same length and can exchange messages. All routers share the same weights: the table 50 × 17 becomes 50 × 64
row by row.

### Neighbors and edges

A **neighbor** is any node at the other end of an edge, not only a router at the other end of a link. The neighbors of a stream
are its source, its rendezvous point (RP), and the routers in its tree and with its receivers. Streams are not
connected to each other; they notice each other through the routers that they share.

There are 13 types of edges, and each has its own weights, because "is my source" and "is linked to me" mean different things:

| Types | A message goes to | Edge features |
|---|---|---|
| `link` | router | 16: 8 of the link in this direction and 8 in the opposite one |
| `tree`, `receiver` | router | 1: the fan-out, or the viewers |
| `source`, `rendezvous_point` | router | – |
| `override_upstream`, `override_neighbor`, `reverse_override_upstream`, `reverse_override_neighbor` | router | – |
| `reverse_tree`, `reverse_receiver` | stream | 1: the fan-out, or the viewers |
| `reverse_source`, `reverse_rendezvous_point` | stream | – |

So a router can get messages over 9 types of edges and a stream over 4. If a node has no edge of some type, such as a stream without a
rendezvous point, it gets no message over that type.

Edges have no embedding and do not come out of a layer. "Loses 40 %" means nothing without the two routers at the ends, so an edge
is only used to make messages between them. Every layer gets the same original edges.

## Inside a graph layer

All three layers look like this, each with its own weights. 50 × 64 routers and 3 × 64 streams go in, and the same shapes come out.

```mermaid
flowchart TD
    in["<b>Embeddings in</b><br/>64 per router and stream"]:::input
    features["<b>Edge features</b><br/>link 16, tree 1, receiver 1"]:::input
    norm["<b>LayerNorm</b><br/>per node type"]
    neighbor["<b>Neighbor</b><br/>Linear, 64 → 64"]
    edge["<b>Edge</b><br/>Linear, 16 or 1 → 64"]
    own["<b>Node itself</b><br/>Linear, 64 → 64"]
    message["<b>Message</b><br/>neighbor + edge"]:::attention
    weight["<b>Attention weight</b><br/>4 heads; weights of a node add up to 1"]:::attention
    weighted["<b>Weighted sum of messages</b><br/>per edge type"]
    single["<b>Source and RP to stream</b><br/>Linear, 64 → 64, no attention"]
    total["<b>Sum over edge types</b><br/>64 per node"]
    gelu["<b>GELU</b><br/>activation"]
    add["<b>Add</b><br/>old embedding + news"]
    out["<b>Embeddings out</b><br/>64 per router and stream"]:::output

    in --> norm
    norm --> neighbor & own
    norm -- "source and RP routers" --> single
    features --> edge
    neighbor --> message & weight
    edge --> message & weight
    own --> weight
    message --> weighted
    weight --> weighted
    weighted --> total
    own --> total
    single --> total
    total --> gelu --> add
    in -- "unchanged" --> add
    add --> out

    classDef input fill:#dbeafe,stroke:#2563eb,color:#111827
    classDef attention fill:#fef3c7,stroke:#d97706,color:#111827
    classDef output fill:#dcfce7,stroke:#16a34a,color:#111827
```

The boxes *Neighbor* and *Node itself* each stand for two Linear steps with weights of their own: one for the attention weight and one
for what is passed on.

### Message

A message is what a node hears over one edge: **what the neighbor is like, plus what the edge to it is like**.

```
neighbor y  +  edge "loses 40 %"  →  message to b
```

Both parts are converted to 64 numbers and added. Without the edge, `b` would learn that `y` is busy, but not that the
link between them loses packets. Edge types without features send just the neighbor.

### Attention weight

A node may get many messages, and not all matter equally. Attention gives each one a weight. The weights of the messages that a node
gets over **one type of edge** add up to 1:

| Message to `b` over `link` | Weight |
|---|---|
| from `y`, whose link loses 40 % | 0.8 |
| from `s`, whose link is fine | 0.2 |

The weight depends on three things, because the question is "how important is *this neighbor*, over *this edge*, for *this
node*?". The node itself asks (the *query*), and neighbor and edge answer (the *key*); the better they match, the higher the weight:

```
match  = query(node) · (key(neighbor) + edge) / √16
weight = softmax of match over the node's messages
```

**Heads.** This is done four times in parallel, each time with other weights and 16 of the 64 numbers. One head may learn to follow
loss and another one delay; nobody tells them what to look for. Their results, 4 × 16, are joined to 64 again. These attention
heads have nothing to do with the [heads that score actions](#advantage-of-an-action).

The edge is in the message as well as in the weight for a reason. If a router has only one link, the weight of that message is always
1, whatever the link is like. If the edge influenced only the weight, the router could not tell that its only link is overloaded.

### Source and RP to stream

A stream has at most one source and one rendezvous point. The attention weight of a single message is always 1, so there would be
nothing to learn. Over `reverse_source` and `reverse_rendezvous_point`, the message is therefore just a Linear
step of the router's embedding, without attention. This path connects a *stream* with these two routers, not the routers with each other.

### Node itself

The node's own embedding is used in two places, with different weights:

- in the **attention weight**, to decide which neighbors matter to it;
- in the **sum**, so that the update depends on the node as well as on its messages.

It is separate from *Neighbor* because the two have different roles: one listens and the other one speaks.

### Sum, GELU and Add

The results of all edge types are added up to 64 numbers per node, which pass through [GELU](#gelu). The result is not
the new embedding but the *news*, which is added to the old one:

```
new embedding = old embedding + GELU(sum over edge types)
```

So a layer only has to learn what changes, nothing known before is lost on the way, and training stays stable with several layers.

### Why three layers

One layer carries information over one edge, so three carry it over three. That goes further than it seems, because a stream
is connected directly to every router of its tree: two routers in the same tree are only two edges apart, however long the
path between them is. The network-wide features and the averages in the summary tell the rest.

After the last layer, a final LayerNorm gives the embeddings that the next steps use.

## Summary

Here the variable number of nodes disappears: any state becomes 64 numbers.

```
Routers  50 × 64  → average over routers →  1 × 64 ─┐
Streams   3 × 64  → average over streams →  1 × 64 ─┼→ joined: 1 × 140 → Linear → GELU → 1 × 64
Network-wide features                    →  1 × 12 ─┘
```

1. **Average** each of the 64 columns. The result is one row for 3 routers or 400, in any order.
2. **Join** the averages and the network-wide features: 64 + 64 + 12 = 140.
3. **Linear and GELU** mix them, so that facts can be combined, such as "many lossy links *and* few protected streams".

An average hides extremes: one router in severe trouble among 50 makes up only 1/50 of it. The network-wide features
make up for this, because they contain the highest utilization, the smallest headroom and the share of lost viewer traffic.

The 64 is a choice, not a calculation: the summary uses the same setting as the embeddings. Details of single nodes do not have to fit
in, because actions read the embeddings of their nodes directly.

## Scores

```
score of an action = value of doing nothing + advantage of the action
```

A score is meant to estimate the **total improvement from now on**: the reward of the action plus the discounted rewards of the steps
after it, if the agent goes on well. In reinforcement learning this is the Q-value.

The network gives it on a compressed scale, `sign(x) * log(1 + |x| / unit)`, because rewards range from about 0.01 to several hundred. The
unit is the setting `MODEL__SCORE_UNIT`. If it is 1, a score of 0.01 means a reward of 0.01, but a score of 4.6 means 100. The action with the highest score is the same on both scales.
[Learning](../README.md#learning) explains why.

### Value of doing nothing

The score of `NoOp`, calculated from the summary alone. The *reward* of `NoOp` is always 0, because nothing changes, but its
score counts what later actions can still gain. So it says roughly how much room for improvement is left: about 0 if the
network is configured well, and clearly more if an action could fix an overloaded link.

It is the same for all actions of a state, so it does not influence which one is chosen. It is needed for training, where scores are
compared with rewards.

### Advantage of an action

How much better or worse the action is than doing nothing. It takes three inputs:

| Input | Question that it answers | Moving the RP of `tv` to `y` |
|---|---|---|
| Allowed actions | What exactly would be done? | the type, stream `tv`, new RP `y`, the distances |
| Embeddings of the touched nodes | What is happening there? | the rows of `tv` and `y`, 64 numbers each |
| Summary | How is the whole network doing? | 64 numbers |

A **head** is a small network that turns them into one number: `Linear → 64 → GELU → Linear → 1`. Each type of
action has its own, because types touch different things and a Linear step has a fixed length of input:

| Type | Input after the summary (64) | Input length |
|---|---|---|
| `NoOp` | no head: its advantage is 0 | – |
| `UseSourceTree` | stream, 3 distances | 131 |
| `MoveRendezvousPoint` | stream, new rendezvous point, 3 distances | 195 |
| `SetBidirectional` | stream, 2 argument values | 130 |
| `SetMofrr` | router, 2 argument values | 130 |
| `SetSptThreshold` | router, 2 argument values | 130 |
| `SetRpfOverride` | router, upstream, neighbor | 256 |
| `RemoveRpfOverride` | router, upstream, current neighbor | 256 |

The argument values are on/off and the threshold. The distances are those from the new root of the tree to the source and to the
receivers, on average and at most.

### How actions and summary are combined

There is one summary but many actions, so the summary is copied to each of them. Actions do not see each other. With two RP moves
and one `SetMofrr` allowed:

1. **Split by type**, because each type has its own head.
2. **Build a row per action.** The action table holds row numbers, by which the embeddings are looked up:

   | Action | Summary (64) | Stream (64) | New RP (64) | Distances (3) |
   |---|---|---|---|---|
   | `tv` → `y` | the summary | row of `tv` | row of `y` | for `y` |
   | `tv` → `b` | the same summary | row of `tv` | row of `b` | for `b` |

3. **Run the head** on each row: 2 × 195 → 2 × 1.
4. **Add the value** and put the results back in the order of the actions:

   | Action | Value | Advantage | Score |
   |---|---|---|---|
   | `NoOp` | 0.50 | – | 0.50 |
   | `tv` → `y` | 0.50 | +0.12 | **0.62** |
   | `tv` → `b` | 0.50 | −0.19 | 0.31 |
   | `SetMofrr` on `y` | 0.50 | −0.02 | 0.48 |

If no advantage is above 0, `NoOp` has the highest score and the agent leaves the network alone.

### From a score to an action

The output has no router names or arguments, only one number per action. The simulator numbers all actions of a network in advance, with
all their values filled in, and the network picks one from this list:

```
highest score → row 1 → the simulator's index 17 → "move the RP of tv to y"
```

- A **router or stream** is a row number, used only to look up its embedding. The network never sees the number itself, only what
  that router is like.
- An **SPT threshold** is a number on a logarithmic scale. The simulator offers a fixed set of them, each as an action of its own.
- An action that is **not allowed** is not in the list, so it cannot be chosen.

## Why any topology fits

The weights describe *how to judge* a router, an edge or an action, and never how many there are:

| Differs between networks | Is the same in all of them |
|---|---|
| the number of routers, streams, edges and actions | the features of each, and the types of edges and actions |
| which router is row 1, which action has index 17 | the meaning of every input of a head |

A head works like a formula in a spreadsheet, written once and copied to as many rows as needed: 20 × 195 → 20 × 1
in a small network, 5,000 × 195 → 5,000 × 1 in a large one. What it learns from moving one rendezvous point applies to all such
moves. The numbering of routers, streams and actions does not influence the scores.

The graph layers run once per state, and all actions share their result, so an action costs only a lookup and its head.

This also has limits:

- A network that *accepts* any size is not automatically *good* at any size. It has to be trained on varied topologies and
  tested on ones that it has not seen.
- Each step shows the result of a single action, so most actions are never tried.
- Among thousands of estimates, the highest one may be the most overestimated one. Training has to counteract this.

## Several states at once

Training learns from many states per update, and scoring them together uses the GPU better. They are joined to **one large graph
whose parts are not connected**, so nothing is padded, even if the networks differ in size:

| | Network A | Network B | Joined |
|---|---|---|---|
| Routers | 50 × 17 | 12 × 17 | 62 × 17 |
| Streams | 3 × 15 | 5 × 15 | 8 × 15 |
| Network-wide features | 1 × 12 | 1 × 12 | 2 × 12 |
| Row of B's first router | – | 0 | 50 |

Edges and actions of B name the new rows. Since no edge leads from A to B, no message does either. Every node and every action also
says which state it belongs to: the averages of the summary are taken per state, which gives 2 × 64, and an action gets the summary
and the value of its own state. So the scores are the same as for each state alone.

## Size

673,864 weights with the default settings:

| Part | Weights |
|---|---|
| Linear steps of the input | 2,176 |
| 3 graph layers, 192,896 each | 578,688 |
| Final LayerNorm | 256 |
| Summary | 9,024 |
| Value of doing nothing | 4,225 |
| 7 heads for the advantages | 79,495 |

Most are in the graph layers, because each of the 13 types of edges has its own in every layer.

## Building blocks

### Linear

Calculates each output as a weighted sum of all inputs, plus a constant:

```
output 1 = 0.8 · utilization − 0.3 · viewers + … + 0.1
```

`17 → 64` means 64 such sums over 17 inputs. The weights are learned, and all rows of a table share them. The outputs have no names: training
decides what they stand for, and a fact is usually spread over several of them.

### LayerNorm

Brings the 64 numbers of **one node** to an average of 0 and a standard deviation of 1. Then it multiplies each of the 64 columns by a learned
factor and adds a learned constant.

```
[2, 4, 6, 8]  →  average 5, deviation 2.24  →  [−1.34, −0.45, 0.45, 1.34]
```

Every layer adds to the embeddings, so without this they could grow from layer to layer, and nodes with large numbers would drown out
the others. It never mixes nodes, so the size of the network does not matter. Routers and streams have separate
factors and constants.

### GELU

A fixed function that is applied to each number separately: `GELU(x) = x · Φ(x)`, where `Φ(x)` is the share of the standard normal
distribution below `x`. Large positive numbers pass almost unchanged, and large negative ones become almost 0:

| x | −3 | −1 | 0 | 1 | 3 |
|---|---|---|---|---|---|
| GELU(x) | −0.004 | −0.16 | 0 | 0.84 | 2.996 |

It is needed because Linear steps in a row are no more than a single one: `3 · (2 · x) = 6 · x`. The bend lets the network learn thresholds,
such as that a load of 60 % is harmless and one of 120 % is not. Unlike a hard cut at 0 (ReLU), it still has a slope for moderately
negative numbers, so they can go on learning.
