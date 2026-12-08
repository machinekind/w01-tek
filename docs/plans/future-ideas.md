# Future ideas and concepts

This document captures exploratory concepts, long-term possibilities and
"what if" ideas that extend beyond the current hardware, software and
operational scope. These are not planned features or committed work —
they are recorded to preserve the thinking and may inform future design
decisions.

## Hot-swappable modules

**Recorded:** 2026-12-08  
**Contributors:** Greg Piotrowski, Marcin Wysocki

### Concept

Enable Wojtek to exchange modular components during operation, such as swapping
a leg to attach specialized end effectors (e.g., boots, grippers, tools) without
requiring a full shutdown or manual disassembly by an operator.

### Motivation

- Adapt to different terrains or tasks without returning to base
- Quick reconfiguration for specialized operations
- Extend capabilities through attachments rather than fixed design

### Open questions

- Mechanical interface: how to ensure reliable mechanical coupling and
  decoupling under field conditions?
- Electrical handover: how to safely transfer power and communication while
  maintaining control stability?
- Control coordination: does the robot need to adopt a specific pose or state
  during the swap?
- Module identification: how does the system recognize and configure for the
  newly attached module?
- Safety: what are the failure modes if a swap is incomplete or a module
  detaches during operation?
- Weight and balance: how do different modules affect the robot's center of
  mass and gait stability?

### Dependencies

- Standardized mechanical and electrical connectors
- Module detection and configuration protocol
- Control system capable of handling dynamic reconfiguration
- Safety interlocks and verification procedures

### Notes

This idea may remain speculative until hardware modularity becomes a design
priority. It is documented here to capture the conversation and may be
revisited if the project scope expands to include field reconfiguration.

---

## Adding new concepts

When recording a new idea:

1. Add a new section below with a descriptive heading
2. Include the date and contributors
3. Describe the concept clearly
4. Note motivations, open questions and dependencies
5. Keep the tone exploratory — these are not commitments
