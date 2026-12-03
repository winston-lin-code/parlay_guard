"""One-time independent external sportsbook dataset acquisition audit.

Does not place real or paper bets. GitHub-hosted runner checks publicly
downloadable CSVs and prints schema, dates and downloadable prop availability.
"""
import csv, io, collections, json, urllib.request, urllib.error

sources = {
 "nba_moneyline_odds": "https://raw.githubusercontent.com/aaryanshah607/nba-line-sheet/main/nba_odds_clean.csv",
 "nba_features": "https://raw.githubusercontent.com/aaryanshah607/nba-line-sheet/main/nba_features.csv",
 "owls_prop_sample": "https://owlsinsight.com/api/historical-data/sample/player_props_closing?format=csv",
 "owls_prop_results_sample": "https://owlsinsight.com/api/historical-data/sample/prop_results?format=csv",
 "owls_game_odds_sample": "https://owlsinsight.com/api/historical-data/sample/closing_odds?format=csv",
}
for name, url in sources.items():
 print("AUDIT_SOURCE", name, url, flush=True)
 try:
  req=urllib.request.Request(url,headers={"User-Agent":"ParlayGuard-Research/1.0"})
  with urllib.request.urlopen(req,timeout=30) as r:
   data=r.read(12_000_000)
   print("HTTP",r.status,"bytes",len(data),"content-type",r.headers.get("Content-Type"), flush=True)
   if len(data)<200 or (r.headers.get("Content-Type","").lower().startswith("text/html")):
    print("BODY_FIRST",repr(data[:500]))
    continue
   try:
    as_text=data.decode("utf-8-sig")
    rows=csv.DictReader(io.StringIO(as_text))
    print("COLUMNS",json.dumps(rows.fieldnames))
    examples=[]
    count=0
    for row in rows:
     count+=1
     if len(examples)<2:examples.append(row)
    print("ROWS",count,"EXAMPLES",json.dumps(examples,ensure_ascii=False)[:1300],flush=True)
   except Exception as e:print("PARSE_ERROR",type(e).__name__,str(e)[:240])
 except Exception as e:print("DOWNLOAD_ERROR",type(e).__name__,str(e)[:500],flush=True)

# Research audit, triggered by branch push.
