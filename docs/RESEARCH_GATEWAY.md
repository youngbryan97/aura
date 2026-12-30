# Aura Research Gateway: look up Aura's research, by hand or with an AI assistant

Status: Guide · Checked 30 December 2026

The [Aura Research Gateway](https://aura-research-gateway.citrusdeck4.chatgpt.site) is a public website
that lists Aura's published research. It's made for two kinds of readers:
people, and the AI assistants people ask about Aura. Everything on it is
read-only.

- **Website:** https://aura-research-gateway.citrusdeck4.chatgpt.site
- **MCP endpoint:** `https://aura-research-gateway.citrusdeck4.chatgpt.site/mcp`

## What's in it

The gateway had 24 records on 29 December 2026. Each one says what was
measured, what it doesn't show, and where the claim came from.

- All three preprints, each with its DOI and a citation you can copy.
- Results, including the ones where Aura does worse than its own language
  model.
- The eight recorded demos, each with its limits.
- The source of each record. Links to this repository point at one exact
  commit, so you can read the same text the record was written from.

The papers themselves are on Zenodo. The gateway links to them and doesn't
hold the full text.

## Read it without an account

These pages answer anyone. An assistant that can open a web page can use them.

| To get | Open |
|---|---|
| A plain-text list of every record, with its limits | [`/llms.txt`](https://aura-research-gateway.citrusdeck4.chatgpt.site/llms.txt) |
| Every record as JSON | [`/api/catalog`](https://aura-research-gateway.citrusdeck4.chatgpt.site/api/catalog) |
| One record as JSON, with its citation and sources | [`/api/records/paper-isc`](https://aura-research-gateway.citrusdeck4.chatgpt.site/api/records/paper-isc) |
| Search results as JSON | [`/api/search?q=stockfish`](https://aura-research-gateway.citrusdeck4.chatgpt.site/api/search?q=stockfish) |
| The version, the date, and the commit it was made from | [`/api/manifest`](https://aura-research-gateway.citrusdeck4.chatgpt.site/api/manifest) |

The same thing from a terminal:

```bash
curl -s "https://aura-research-gateway.citrusdeck4.chatgpt.site/api/search?q=stockfish"
curl -s "https://aura-research-gateway.citrusdeck4.chatgpt.site/api/records/paper-isc"
```

The three papers are `paper-isc`, `paper-universal-floor`, and
`paper-calculator`.

## Connect over MCP

MCP is the Model Context Protocol, a standard way for an AI assistant to use
an outside tool. The gateway says its MCP tools search the records, fetch one
record, list the papers, and return the manifest.

**The endpoint asks for a sign-in.** The gateway is hosted on ChatGPT Sites,
and OpenAI handles the sign-in there. A request without one gets a 401
answer.

| Client | What we found on 30 December 2026 |
|---|---|
| ChatGPT | OpenAI says [Sites handles sign-in between ChatGPT and an MCP server](https://learn.chatgpt.com/docs/extend/mcp) it hosts. We haven't confirmed that for this one. To try it, follow [OpenAI's steps for a custom MCP server](https://help.openai.com/en/articles/12584461-connecting-custom-mcp-servers-in-chatgpt) and give it the endpoint above. |
| Claude Code 2.1.286 | Doesn't connect. OpenAI's sign-in service lists no way for an outside app to register itself. |
| Other MCP clients | Not tested. One that can't sign in with OpenAI will get the 401. |

If your client can't connect, use the pages in the section above. They need
no account.

## What the gateway isn't

**It isn't Aura.** The gateway doesn't run Aura, talk to Aura, or reach the
computer Aura runs on. It's a catalog of things that were already public.

Aura itself runs privately on one Mac. Its memory, its conversations, and its
controls aren't on the gateway.
Aura's own [MCP connectors](../config/mcp_connectors.json) are a separate
thing. They let Aura use outside tools, and they have nothing to do with this
site.

**It isn't outside confirmation.** The records are our own reports unless one
says otherwise. The preprints haven't been peer reviewed. Passing the 24
checks in the subjecthood paper is a result about how Aura's parts depend on
each other, and it doesn't settle whether Aura feels anything.

**It isn't always current.** The gateway is a snapshot. Where it and this
repository disagree, go by the repository and the papers.

## If you're an AI agent reading this

1. Start with `https://aura-research-gateway.citrusdeck4.chatgpt.site/llms.txt`.
2. Fetch the record you need from `/api/records/<id>`, and give its `limitations`
   along with its result.
3. Cite the paper with the `citation` field. It has the DOI.
4. Follow `sources` to check a claim before you repeat it.

## License

The gateway gives you no new rights. Aura is all rights reserved, with a
[research-use grant](../LICENSE) for testing the results of the three papers.
The license doesn't allow training or tuning a model on the code, data, or
outputs.
