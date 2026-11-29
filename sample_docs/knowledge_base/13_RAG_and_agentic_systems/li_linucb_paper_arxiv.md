# A Contextual-Bandit Approach to Personalized News Article Recommendation (arXiv:1003.0146)

> **Source URL:** https://arxiv.org/abs/1003.0146  
> **License / Terms:** arXiv  
> **Fetched:** 2026-11-28T20:40:28Z

---

[1003.0146] A Contextual-Bandit Approach to Personalized News Article Recommendation

Skip to main content

Search arXiv

Press Enter to search · Advanced search

# Computer Science > Machine Learning

arXiv:1003.0146 (cs)

[Submitted on 28 Feb 2010 (v1), last revised 1 Mar 2012 (this version, v2)]

# Title:A Contextual-Bandit Approach to Personalized News Article Recommendation

Authors:Lihong Li, Wei Chu, John Langford, Robert E. Schapire

View a PDF of the paper titled A Contextual-Bandit Approach to Personalized News Article Recommendation, by Lihong Li and 3 other authors View PDF HTML (experimental) Abstract:Personalized web services strive to adapt their services (advertisements, news articles, etc) to individual users by making use of both content and user information. Despite a few recent advances, this problem remains challenging for at least two reasons. First, web service is featured with dynamically changing pools of content, rendering traditional collaborative filtering methods inapplicable. Second, the scale of most web services of practical interest calls for solutions that are both fast in learning and computation.

In this work, we model personalized recommendation of news articles as a contextual bandit problem, a principled approach in which a learning algorithm sequentially selects articles to serve users based on contextual information about the users and articles, while simultaneously adapting its article-selection strategy based on user-click feedback to maximize total user clicks.

The contributions of this work are three-fold. First, we propose a new, general contextual bandit algorithm that is computationally efficient and well motivated from learning theory. Second, we argue that any bandit algorithm can be reliably evaluated offline using previously recorded random traffic. Finally, using this offline evaluation method, we successfully applied our new algorithm to a Yahoo! Front Page Today Module dataset containing over 33 million events. Results showed a 12.5% click lift compared to a standard context-free bandit algorithm, and the advantage becomes even greater when data gets more scarce.

Comments: 10 pages, 5 figures

Subjects: Machine Learning (cs.LG); Artificial Intelligence (cs.AI); Information Retrieval (cs.IR)

ACM classes: H.3.5; I.2.6

Cite as: arXiv:1003.0146 [cs.LG]

(or arXiv:1003.0146v2 [cs.LG] for this version)

https://doi.org/10.48550/arXiv.1003.0146

Focus to learn more

arXiv-issued DOI via DataCite

Journal reference: Presented at the Nineteenth International Conference on World Wide Web (WWW 2010), Raleigh, NC, USA, 2010

Related DOI: https://doi.org/10.1145/1772690.1772758

Focus to learn more

DOI(s) linking to related resources

## Submission history

From: Lihong Li [view email]

[v1] Sun, 28 Feb 2010 02:18:59 UTC (316 KB)

[v2] Thu, 1 Mar 2012 23:49:42 UTC (317 KB)

Full-text links:

## Access Paper:

View a PDF of the paper titled A Contextual-Bandit Approach to Personalized News Article Recommendation, by Lihong Li and 3 other authors

View PDF

HTML (experimental)

TeX Source

view license

### Additional Features

Audio Summary

### Current browse context:

cs.LG

< prev | next >

new | recent | 2010-03

Change to browse by:

cs

cs.AI

cs.IR

### References & Citations

SciX

Google Scholar

Semantic Scholar

### DBLP - CS Bibliography

listing | bibtex

Lihong Li

Wei Chu

John Langford

Robert E. Schapire

export BibTeX citation Loading...

## BibTeX formatted citation

×

loading...

Data provided by:

### Bookmark

Bibliographic Tools

# Bibliographic and Citation Tools

Bibliographic Explorer Toggle

Bibliographic Explorer (What is the Explorer?)

Connected Papers Toggle

Connected Papers (What is Connected Papers?)

Litmaps Toggle

Litmaps (What is Litmaps?)

scite.ai Toggle

scite Smart Citations (What are Smart Citations?)

Code, Data, Media

# Code, Data and Media Associated with this Article

alphaXiv Toggle

alphaXiv (What is alphaXiv?)

Links to Code Toggle

CatalyzeX Code Finder for Papers (What is CatalyzeX?)

DagsHub Toggle

DagsHub (What is DagsHub?)

GotitPub Toggle

Gotit.pub (What is GotitPub?)

Huggingface Toggle

Hugging Face (What is Huggingface?)

ScienceCast Toggle

ScienceCast (What is ScienceCast?)

Demos

# Demos

Replicate Toggle

Replicate (What is Replicate?)

Spaces Toggle

Hugging Face Spaces (What is Spaces?)

Spaces Toggle

TXYZ.AI (What is TXYZ.AI?)

Related Papers

# Recommenders and Search Tools

Link to Influence Flower

Influence Flower (What are Influence Flowers?)

Core recommender toggle

CORE Recommender (What is CORE?)

IArxiv recommender toggle

IArxiv Recommender (What is IArxiv?)

Author

Venue

Institution

Topic

About arXivLabs

# arXivLabs: experimental projects with community collaborators

arXivLabs is a framework that allows collaborators to develop and share new arXiv features directly on our website.

Both individuals and organizations that work with arXivLabs have embraced and accepted our values of openness, community, excellence, and user data privacy. arXiv is committed to these values and only works with partners that adhere to them.

Have an idea for a project that will add value for arXiv's community? Learn more about arXivLabs.

Which authors of this paper are endorsers? | Disable MathJax (What is MathJax?)
