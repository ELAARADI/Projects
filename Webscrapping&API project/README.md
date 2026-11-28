# Fund data collection and REST API

[Portfolio](../README.md)

Python web scraping and a Flask/Flask-RESTful interface for fund information.

| File | Purpose |
| --- | --- |
| [Webscrapping.py](Webscrapping.py) | Collect fund data using requests and BeautifulSoup; format results as a pandas DataFrame |
| [API_construction.py](API_construction.py) | Fund resources and filtering routes by risk, performance and manager |
| [code_html.html](code_html.html) · [style.css](style.css) | Existing frontend assets |

The scripts depend on external data and Python libraries including requests, pandas, BeautifulSoup and Flask. Current availability of the external sources and successful API execution have not been verified.
