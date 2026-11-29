# Thymos distillation kit (phase 1)

Sources: `ref-linear/light/` (short names below), measured with PIL (`tools/m.py`). Crops in `crops/`.
Short names: inbox = ccd9…2352x1380, issue = 8911…2352x1672, side = 88c9…, contrast = e044…, doc = c171…, chart = cd6f…, road = 2218….

## Scale (image px per CSS px)
| Shot | Evidence | Scale |
|---|---|---|
| inbox | sidebar « Inbox » cap height 7 px; Inter cap = 0.727 em, so 13 px gives 9.45 | 0.74 |
| issue | sidebar « Inbox » cap 9 px; description « W » cap 10 px | about 0.95 |
| chart | axis label « N » cap 23 px, 12 px label | about 2.4 |
JPEG compression and anti-aliasing make thin text look lighter. Measured darkest pixels of small text are lighter than the real colour.

## Surfaces and lines
| Token | Value | Where |
|---|---|---|
| page | #ffffff | given; inbox list x=380 |
| sidebar | #f8f8f8 | given (the issue shot uses a grey variant: #e5e5e5 sidebar, #f2f2f2 content) |
| surface 1 / 2 | #fbfbfb / #f2f2f2 | given; issue panels #f2f2f2 |
| hover | #ededed | given |
| sidebar selected | #f2f3f8 (cool tint) | inbox x=150, y 165→186 |
| list selected | #f0f4ff + 2 px accent bar on the left | inbox x=380 y 332→384; bar x 238→240 #6e73b5 |
| hairline | #e5e5e5 | given; issue column borders x=302, 679 |
| strong divider | #d0d0d0 | given |
| chart leader line | #dadada, 1 px | chart x=643→645 |
| chart baseline | #e3e3e3 | chart y=1010 |
| chart page | #f8f8f8 | chart (20,20) |

## Text
| Token | Measured | Use | Where |
|---|---|---|---|
| t1 | #111312 | titles | inbox « Update copy » (562,218,670,236) |
| t2 | #48494d (nav #4a4d54) | body, nav | inbox comment (606,529,700,542) |
| t3 | #6b6c6e | property labels, meta | inbox « Status » (1284,182,1320,194) |
| section label | #747476 | sidebar sections | inbox « Favorites » (81,297,125,310) |
| t4 | #929294 | placeholder, timestamps | inbox « Add description… » (562,262,660,276) |
| chart annotation | #18181a title, #424242 date | | chart (365,330,580,410) |

## Type (Inter)
| Role | Cap measured | CSS size | Where |
|---|---|---|---|
| nav, row, property | 7 px (inbox) / 9 px (issue) | 13 px, weight 500 nav | inbox (100,168,106,184) |
| section label | 6 px | 12 px, 500 | inbox (81,297,88,310) |
| uppercase panel head | 7 px (issue) | 11 px, 500, +0.04em | issue « PROPERTIES » (1347,120,1356,136) |
| list header | 10 px (issue) | 14 px, 500 | issue « Inbox » (319,116,327,136) |
| issue title | 13 px (inbox) | 24 px, 600 in Linear; kit uses 20 px for a detail pane | inbox (562,218,576,236) |
| section title « Activity » | 9 px (inbox) | 16 px, 600 | inbox (562,438,574,452) |
| reading body | 8 px (inbox) / 10 px (issue) | 14 to 15 px | inbox (606,529,620,542) |

## Geometry
| Token | Measured | CSS | Where |
|---|---|---|---|
| sidebar width | 172 px | 232 px | inbox x 66→238 |
| nav row height | 22 px | 30 px, radius 4 | inbox x=150 y 165→186 |
| inbox two-line row pitch | 55 px | 74 px in Linear; kit 56 px min | inbox titles y 130,185,240,290 |
| activity row pitch | 29 px | 29 px | issue y 579,608,637,666 |
| property row pitch | 41 px | 32 px kit (Linear inbox 55 px is roomier) | inbox y 188,229,270 |
| property label → value | 77 px | 96 px column | inbox x 1285→1362 |
| status icon | 11 px | 14 px, ring stroke 1.5 | inbox (487,175,501,189) |
| chart line stroke | 4 px | 1.75 px | chart x=1480 y 474→478 |

## Colours of state and chart
| Token | Measured | Kit value | Where |
|---|---|---|---|
| accent / done | #555a9e (JPEG), axis #5c67da | #5e6ad2 | inbox done icon; chart y=1009 |
| in progress | #beb540 (JPEG) | #f2c94c | inbox (487,120,501,134) |
| todo ring | #b1b1b1 | #b1b1b1 | inbox (487,506,501,520) |
| started | orange ring | #f2994a | inbox y=292 |
| chart grey series | #515153 | #515153 | chart (1440,470,1530,482) |
| chart yellow / blue | #f3d76c / #5c67da | #f2c94c / #5e6ad2 | chart x=1100 |
| chart area fill | #616bc0 at top, fades to page | accent 42 % → 0 % | chart (1300,580), (1000,890) |
| today line | #e15b5c | #e15b5c | chart (1532,700) |
| milestone marker | diamond #555 | #555 | chart |

## Header spec (Monarch AppBar, from code; no live capture)
Source: `frontend/src/layout/Header.tsx`, `sdk/sdk-frontend/src/ui/frame.tsx` (AppBar, BarButton, BarAccount), `ui/chrome.css` l.47-65 and 209-240, `ui/brand.css` l.8-47, `ui/avatar.tsx`.
| Part | Value |
|---|---|
| height | 56 px (`--bar-h`) |
| padding | 0 12 px right, left `calc(56px/2 - 11px)` = 17 px |
| gap | 2 px |
| background | linear-gradient(180deg, rgba(255,255,255,.86), rgba(255,255,255,.78)) over ground #ffffff, blur(20px) saturate(190%) |
| rule | `inset 0 1px 0 rgba(255,255,255,.95), 0 1px 0 rgba(60,60,67,.16)` |
| order | mark 22×22 · spacer · tools · rule · name · rule · icon buttons · account |
| rules | 1 × 20 px, margin 0 8 px, rgba(28,32,36,.10) |
| name | lockup image 15 px tall (Thymos: wordmark 15 px, 600, uppercase, +0.08em) |
| icon buttons | 28 × 28, radius 4, ghost, icon 14 px, stroke 2, ink #44403c, hover rgba(28,32,36,.06) |
| buttons, in order | Palette (⌘K), bell (access requests), reload, theme |
| account | initials only, 28 px circle, ring inset 1.5 px #80838d, Geist 500 at 0.38 × size (10.6 px), ink #0f1115 |
| Thymos mark | `M2 40a24 24 0 1 0 48 0a24 24 0 1 0-48 0Zm28 0a24 24 0 1 0 48 0a24 24 0 1 0-48 0Z`, viewBox 0 0 80 80, evenodd |

## Doctrine added (ECRANS.md, Palantir Workshop guidelines)
Buttons by intent: none = secondary, primary accent = advance, success green = validate/transmit, warning amber = set aside, danger red = delete. One primary per group, on the left, with an icon showing the result, sentence-case label. Section headers show a count tag. Detail panel collapses in place (`<details>`), never an overlay. The decision inbox uses list + detail + actions. The action log has one row per action, with its effect.

## Not matched
- Live Monarch header: the `shots-main` worktree has no `frontend/node_modules` (its root link points to proto-parcours, where vite is missing too), so `vite` does not start. The header was rebuilt from its code. No repo file was changed, no server stays running.
- No original in the 13 shots for: small multiples, heatmap, drawer, empty state, coloured intent buttons. These use the measured chart and line tokens.
- Linear icons are its own set; the kit uses Lucide-style 1.5 px strokes.
- The kit uses web Inter, not Inter Variable / Inter Display.
- The scale differs between shots (0.74 vs 0.95). Linear's roomier rows (74 px inbox, 55 px properties) were kept tighter in the kit (56 px, 32 px). Pick one before building the screens.
