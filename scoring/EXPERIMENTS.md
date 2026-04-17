# Experiment Overview

## whatcounts_main

Tests whether exact-count performance changes when the only intended difference
between examples is the semantic class of the listed items. The result is meant
to establish whether the task remains non-trivial and whether performance is
content-dependent under a fixed evaluation protocol.

## explicit_separator

Tests the same exact-count task after the prompt explicitly identifies the pipe
character as the item separator. This checks whether clarifying the input format
changes average counting accuracy or the semantic-class accuracy gap.

## xml_wrapping

Tests the same exact-count task after each listed item is wrapped in XML-style
item tags. This checks whether adding item boundaries changes average counting
accuracy or the semantic-class accuracy gap.
