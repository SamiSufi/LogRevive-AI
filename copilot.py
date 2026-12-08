"""Local, deterministic command interpreter. No external language model or API."""
import re

def interpret(command):
    t=' '.join(command.lower().strip().split()).rstrip('?.!')
    if re.fullmatch(r'(?:zoom (?:in)?\s*(?:to|into)?\s*|show |go to |jump to )?(?:gap|damaged interval)\s*(\d+)',t):
        return ('gap',int(re.search(r'\d+',t).group()))
    if t in ('zoom into the damaged area','zoom into first gap','zoom to first gap','first gap'):
        return ('gap',1)
    if t in ('full log','show full log','reset zoom','zoom out'):
        return ('full',None)
    depth=re.fullmatch(r'(?:zoom (?:to|into)|show depth|depth)\s+(-?\d+(?:\.\d+)?)\s*(?:to|–|-)\s*(-?\d+(?:\.\d+)?)\s*(?:ft|m)?',t)
    if depth: return ('depth',(float(depth[1]),float(depth[2])))
    if t in ('hide estimates','hide predictions','hide model estimates','hide recovery'):
        return ('show',False)
    if t in ('show estimates','show predictions','show model estimates','recover missing data','reconstruct missing sections','recover missing sections'):
        return ('show',True)
    limit=re.fullmatch(r'(?:set )?(?:maximum |max )?gap(?: limit)?(?: to)? (\d+)(?: samples)?',t)
    if limit: return ('limit',int(limit[1]))
    if t in ('find damaged sections','find damaged intervals','list gaps','show gaps','where are the gaps','find gaps'):
        return ('gaps',None)
    if t in ('how accurate is this','accuracy','check accuracy','explain accuracy','validate','qc'):
        return ('accuracy',None)
    if t in ('summarise log','summarize log','summary','analyse log','analyze log'):
        return ('summary',None)
    if t in ('generate report','generate a report','qc report','export report'):
        return ('report',None)
    return ('help',None)

HELP='Try: Find damaged sections · Zoom to gap 1 · Zoom to 40–50 · Recover missing data · How accurate is this? · Generate report · Full log. Commands apply to the confirmed single-curve LogView.'
