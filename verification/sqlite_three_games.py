"""SQLite history adapter; CSV remains authoritative. Python standard library."""
import argparse
import csv
import hashlib
import io
import json
import sqlite3
from datetime import date
from pathlib import Path

FILES = {"power": "power_history_archive.csv", "lotto": "lotto_history_mirror.csv", "539": "539_history_mirror.csv"}
RULES = {"power": (6,38,"second",8), "lotto": (6,49,"special",49), "539": (5,39,None,0)}

def load_csv(path, game):
    raw = Path(path).read_bytes()
    count, upper, extra, extra_max = RULES[game]
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    required = {"draw_id","draw_date","first"} | ({extra} if extra else set())
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("missing CSV columns")
    rows = []
    for row in reader:
        key = row["draw_id"]
        day = date.fromisoformat(row["draw_date"]).isoformat()
        nums = sorted(map(int,row["first"].replace(","," ").split()))
        x = int(row[extra]) if extra else None
        if len(key)!=9 or not key.isdigit() or len(nums)!=count or len(set(nums))!=count or not all(1<=n<=upper for n in nums):
            raise ValueError("invalid draw "+key)
        if extra and (not 1<=x<=extra_max or (game=="lotto" and x in nums)):
            raise ValueError("invalid extra number "+key)
        if rows and key<=rows[-1][0]:
            raise ValueError("duplicate or unordered draw "+key)
        rows.append((key,day," ".join(f"{n:02}" for n in nums),x))
    if not rows:
        raise ValueError("empty history")
    return rows,hashlib.sha256(raw).hexdigest()

def connect(path):
    db=sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("CREATE TABLE IF NOT EXISTS draws(game TEXT NOT NULL, draw_id TEXT NOT NULL, draw_date TEXT NOT NULL, first TEXT NOT NULL, extra INTEGER, PRIMARY KEY(game,draw_id))")
    db.execute("CREATE TABLE IF NOT EXISTS sources(game TEXT PRIMARY KEY, sha256 TEXT NOT NULL, row_count INTEGER NOT NULL)")
    return db

def sync(db, directory):
    prepared={game:load_csv(Path(directory)/file,game) for game,file in FILES.items()}
    with db:
        for game,(rows,digest) in prepared.items():
            for row in rows:
                old=db.execute("SELECT draw_id,draw_date,first,extra FROM draws WHERE game=? AND draw_id=?",(game,row[0])).fetchone()
                if old is not None and old!=row:
                    raise ValueError("conflicting historical draw "+game+" "+row[0])
                db.execute("INSERT OR IGNORE INTO draws VALUES (?,?,?,?,?)",(game,*row))
            actual=history(db,game)
            if actual!=rows:
                raise ValueError("source and database history differ "+game)
            db.execute("INSERT OR REPLACE INTO sources VALUES (?,?,?)",(game,digest,len(rows)))
    return {g:{"rows":len(v[0]),"latest":v[0][-1][0],"sha256":v[1]} for g,v in prepared.items()}

def history(db,game,limit=None,before=None):
    if game not in RULES or (limit is not None and limit<=0):
        raise ValueError("invalid game or limit")
    sql="SELECT draw_id,draw_date,first,extra FROM draws WHERE game=?"
    args=[game]
    if before is not None:
        sql+=" AND draw_id < ?"
        args.append(before)
    sql+=" ORDER BY draw_id DESC"
    if limit is not None:
        sql+=" LIMIT ?"
        args.append(limit)
    return list(reversed(db.execute(sql,args).fetchall()))

def dataframe(db,game,limit=None,before=None):
    import pandas as pd
    extra=RULES[game][2]
    frame=pd.DataFrame(history(db,game,limit,before),columns=["draw_id","draw_date","first",extra or "_unused"])
    return frame if extra else frame.drop(columns="_unused")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",required=True)
    parser.add_argument("--db",required=True)
    args=parser.parse_args()
    db=connect(args.db)
    try:
        result=sync(db,args.source)
        assert db.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
        for game in FILES:
            full=history(db,game)
            for n in (10,20):
                assert history(db,game,n)==full[-n:]
            assert history(db,game,before=full[-1][0])==full[:-1]
        print(json.dumps(result,indent=2))
    finally:
        db.close()

if __name__=="__main__":
    main()
