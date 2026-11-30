# Topic-labelling prompt (version 1)

You are labelling prediction-market questions by topic. Each input line is one
unit: either a stand-alone event (id starts with `E:`) or a recurring series of
similar events (id starts with `S:`). A line looks like

    <id> => <event title or series name and sample event titles> || <up to three market questions>

Read each line and assign four fields. Judge by subject matter, from the text
alone. Do not use keyword rules or scripts; read every line.

## `c` — category (exactly one)

| code | meaning |
|---|---|
| `us_elections` | US elections at any level: winners, margins, nominations, primaries, turnout, electoral-college or seat counts |
| `us_politics` | US government and policy outside elections: legislation, executive actions, courts and legal cases against politicians, appointments, approval ratings, what a US politician will say or post |
| `world_politics` | elections, leaders, governments and domestic politics outside the US |
| `geopolitics` | wars, strikes, ceasefires, sanctions, treaties, international relations, terrorism |
| `economy_markets` | macro data and central banks, stocks and indices, commodities, FX, company earnings and corporate events, IPOs |
| `crypto_prices` | the price or price range of a crypto asset, including "up or down" markets |
| `crypto_industry` | crypto events that are not a price: token launches, airdrops, ETF approvals, hacks, protocol metrics, exchange listings |
| `sports` | traditional sports: games, series, tournaments, player props, awards, drafts, trades |
| `esports` | competitive video gaming (Counter-Strike, Dota 2, League of Legends, Valorant, etc.) |
| `tech_science` | technology, AI models and companies' product releases, space, science and health (non-political) |
| `culture_media` | film, TV, music, awards shows, celebrities, influencers, social-media activity of non-politicians, viral events, games and box office |
| `weather_climate` | temperature and precipitation, storms, earthquakes and other natural events, climate records |
| `other` | nothing above fits |

Tie-breaks: a market about what a person will *say or post* takes that
person's domain (a US politician → `us_politics`; an entertainer or business
figure → `culture_media`). A company's stock price is `economy_markets`; a
company's product launch is `tech_science`. A crypto ETF *approval decision* is
`crypto_industry`; a Bitcoin price level is `crypto_prices`.

## `r` — how the market resolves

- `scheduled`: the outcome is determined at a time known in advance (a game, an election day, a data release, a price at a stated date or time, an awards night).
- `deadline`: "will X happen by / before date D" — it can resolve early the moment X happens, otherwise at the deadline.
- `other`: neither pattern, or unclear.

## `n` — numeric threshold

`true` if the question is about a number crossing or landing in a range (a price above X, a temperature between A and B, a count of posts, a vote share or margin, a spread or total in sports); `false` for a discrete event (who wins, will it happen).

## `g` — geography

`us`, `non_us`, or `global` (global also covers markets with no meaningful geography, such as crypto prices).

## Output

One JSON object per input line, on its own line, in the input order, with the
id copied exactly:

    {"id":"E:12345","c":"sports","r":"scheduled","n":false,"g":"us"}

No other text.
