from statistics import median
for c in range(9):
 def med(t):
  rows=[float(timing) for ext in ['log','extra'] for line in open(f'{t}.{ext}') for i,rep,timing in [line.split()] if int(i)==c and int(rep)>0]
  return median(rows)
 a,b,d=map(med, ['base','combined','reuse'])
 print(c,*[round(x,2) for x in [a,b,d,a/b,a/d]])
