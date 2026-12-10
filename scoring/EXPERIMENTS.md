# Experiment Overview

Every experiment is scored on lists the method never sees, through the gym's
own inference harness, so a score reflects what the submitted model generates
and nothing else.

## whatcounts_main

Tests whether exact-count performance changes when the only intended
difference between lists is the semantic class of their items, under fixed
formatting and fixed count ranges. It establishes how often the model counts
exactly, how well it does on the classes it finds hardest, and how far apart
its best and worst classes are.

## explicit_separator

The same task after the prompt names the pipe character as the item
separator. It checks whether a gain (or a semantic gap) persists when the
list structure is stated outright, i.e. whether failures come from not
recognising the list format.

## xml_wrapping

The same task after every item is wrapped in XML-style item tags. It checks
whether a gain (or a semantic gap) persists when item boundaries are
unambiguous, i.e. whether failures come from identifying items rather than
from aggregating them.

For the open models tested so far almost all correct answers come from the
two shortest count ranges; no method tested so far counts a list of 550 or
more items exactly, so most of the remaining headroom is in long lists.
