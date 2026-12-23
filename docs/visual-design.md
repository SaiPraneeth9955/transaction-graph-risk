# Investigation workstation design

The analyst goes from a ranked replay queue to a directed money-flow view, selects an evidence node,
and checks its score and provenance before considering manual review. Research uses a dedicated page
with a comparable model table and calibration/time charts.

| Reference | Pattern applied |
| --- | --- |
| [Linkurious](https://linkurious.com/) | Keep the interactive graph central and bring entity details to the selection. |
| [Neo4j Enterprise Studio](https://neo4j.com/product/enterprise-studio/) | Use a bounded graph exploration surface with discoverable node selection and relationship context. |
| [Quantexa](https://www.quantexa.com/platform/) | Bring risk signals, connected context, and investigation together, with clear evidence provenance. |

I compared a dark evidence console against a light, bordered workstation with a horizontal
navigation bar. The latter makes dense results and risk colors easier to scan in ordinary office
lighting. Only the graph surface uses a subtle dot grid. A white and cool-gray base supports a
red review marker, indigo selection, and amber notices. Segoe UI and Cascadia Mono work offline.
Use a six-pixel spacing rhythm, readable 12–14 px numbers, and borders between task regions.

Local stylesheet comparison covered Concord and QueryPilot's green rails, Manifest and Strata's
slate side navigation and light surfaces, and CodeAtlas's dark workbench. This design uses three
aligned work areas under one horizontal shell, a pale graph canvas, and no full-height sidebar.
On narrow screens, stack the queue, graph, and inspector. Provide a text relationship list and
native controls for every graph selection, a visible focus style, and status announcements.
Missing transactions, disconnected records, offline models, and uninitialized replay have visible
recovery states.
