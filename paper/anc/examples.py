"""Finite examples for Hidden physical observables can be generic. Python 3.11 or later."""
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import product
from math import prod
import json
from pathlib import Path


def check(ok, *detail):
    if not ok:
        raise AssertionError(detail)


def kinetics():
    # An exact finite test of the change of clock.  Engine A iterates the
    # Kolmogorov generator. B uses partial fractions for the tilted birth
    # chain, shifts the poles back and weights the residues.
    s = F(7, 5)
    rates = [(F(320 + (23*i) % 73, 100), F(101 + (31*i) % 90, 100))
             for i in range(12)]
    r = [a for a, b in rates]
    h = [a+b for a, b in rates]
    g = [a-s for a in h]
    check(min(g) > 0 and len(set(g)) == len(g))
    v = [F(1)] + [F(0)]*(len(h)-1)
    comparisons = 0
    residues = []
    for n in range(len(h)):
        tilt = prod(r[i]/g[i] for i in range(n))
        residues.append([F(tilt) * prod(g[:n]) /
                         prod(g[j]-g[i] for j in range(n+1) if i != j)
                         for i in range(n+1)])
    for k in range(28):
        for n in range(len(h)):
            b = sum(w*(-g[i]-s)**k for i, w in enumerate(residues[n]))
            check(b == v[n], n, k)
            comparisons += 1
        v = [(r[i-1]*v[i-1] if i else 0) - h[i]*v[i] for i in range(len(h))]
    # The log equation via exact products for rational frequencies, versus
    # Newton's method on logarithms.  These are proxy frequencies only.
    probes = [(F(13,4), F(11,10)), (F(15,4), F(6,5)),
              (F(7,2), F(9,5)), (F(19,5), F(19,10))]
    roots = []
    with localcontext() as ctx:
        ctx.prec = 70
        dec = lambda x: Decimal(x.numerator)/Decimal(x.denominator)
        for a in (F(1,8), F(1,3), F(7,16), F(5,6)):
            m, d = a.numerator, a.denominator
            weights = [d-m, d-m, m, m]
            def sign_test(t):
                return prod(((x+y-t)/x)**w
                            for (x,y),w in zip(probes,weights)) - 1
            lo, hi = F(1), F(2)
            for _ in range(125):
                z = (lo+hi)/2
                if sign_test(z) > 0:
                    lo = z
                else:
                    hi = z
            t = Decimal('1.5')
            for _ in range(12):
                f = sum(w*((dec(x+y)-t)/dec(x)).ln()
                        for (x,y),w in zip(probes,weights))
                t += f / sum(w/(dec(x+y)-t) for (x,y),w in zip(probes,weights))
            check(dec(lo) <= t <= dec(hi))
            l, u = [sum(((dec(x+y)-t)/dec(x)).ln()
                        for x,y in probes[i:i+2]) for i in (0,2)]
            check(abs(l/(l-u)-dec(a)) < Decimal('1e-60'))
            roots.append({'test_fraction': str(a), 'root': format(t,'.24f'),
                          'bracket': [str(lo), str(hi)]})
    return {'exact_derivative_matches': comparisons, 'proxy_roots': roots}


def sweep_paths():
    # Engine A builds complete sweeps from the simulated tape step. Engine B
    # reconstructs the possible neighbours by local guards in both directions.
    # State = (mode, cursor, payload, marker, control, tape, history)
    # For this fixture only, work states are (0,1,2), 2 is halt.
    def step(q, letter, b, at_left):
        check(q in (0, 1))
        d = (q+2*b+letter) % 3 - 1
        return (2 if q and letter and not b else q ^ b ^ letter,
                1-letter if b else q, max(0,d) if at_left else d)
    def changed(w, i, a):
        return w[:i]+(a,)+w[i+1:]
    def whole(bits):
        w, j, q, records = (0,)*(len(bits)+2), 0, 0, ()
        path = [('B',0,None,j,q,w,records)]
        for t, b in enumerate(bits):
            path += [('L',i,b,j,q,w,records) for i in range(t,j-1,-1)]
            if q == 2:
                return path, True
            old = (q,w[j],b,j==0)
            new, a, d = step(*old)
            w = changed(w,j,a)
            path += [('R',i,old,j+d,new,w,records) for i in range(j,t+1)]
            q, j, records = new, j+d, records+(old,)
            path.append(('B',t+1,None,j,q,w,records))
        return path, False
    def local(state, bits):
        mode, i, p, j, q, w, records = state
        empty = lambda x: x < 0 or x >= len(records)
        prev, nxt = [], []
        kill = False
        if mode == 'B':
            if not empty(i-1):
                prev.append(('R',i-1,records[i-1],j,q,w,records[:-1]))
            if i < len(bits):
                nxt.append(('L',i,bits[i],j,q,w,records))
        elif mode == 'L':
            if empty(i) and bits[i] == p:
                prev.append(('B',i,None,j,q,w,records))
            if not empty(i) and i+1 != j:
                prev.append(('L',i+1,p,j,q,w,records))
            if j == i:
                if q == 2:
                    kill = True
                else:
                    old = q,w[i],p,i==0
                    new,a,d = step(*old)
                    nxt.append(('R',i,old,i+d,new,changed(w,i,a),records))
            else:
                if i > 0 and not empty(i-1):
                    nxt.append(('L',i-1,p,j,q,w,records))
        else:
            new,a,d = step(*p)
            if j == i+d and (q,w[i],i==0) == (new,a,p[3]):
                prev.append(('L',i,p[2],i,p[0],changed(w,i,p[1]),records))
            if not empty(i-1) and i+d != j:
                prev.append(('R',i-1,p,j,q,w,records))
            if empty(i):
                nxt.append(('B',i+1,None,j,q,w,records+(p,)))
            elif i+1+d != j:
                nxt.append(('R',i+1,p,j,q,w,records))
        return prev,nxt,kill
    count, terminals, turns = 0, 0, set()
    for bits in product((0,1), repeat=9):
        path, dead = whole(bits)
        terminals += int(dead)
        for i,state in enumerate(path):
            prev,nxt,kill = local(state,bits)
            check(prev == (path[i-1:i] if i else []), 'predecessor', i, state)
            check(nxt == path[i+1:i+2] and kill == (dead and i+1 == len(path)),
                  'successor', i, state)
            count += 1
            if state[0] == 'R':
                turns.add(step(*state[2])[-1])
    check(len(turns) == 3 and 0 < terminals < 512)
    return {'words':512, 'states_with_both_directions_checked':count,
            'terminal_words':terminals,'displacements':sorted(turns)}


def squared_projection(rows, root):
    # Orthogonalize the physical constraint rows exactly over Q.  The
    # projected squared norm is one minus the row-space contribution.
    def inner(a,b):
        return sum(v*b.get(k,0) for k,v in a.items())
    basis, ans = [], F(1)
    for row in rows:
        w = dict(row)
        for u, norm in basis:
            c = F(inner(w,u),norm)
            if c:
                for k, v in u.items():
                    w[k] = w.get(k,0)-c*v
        w = {k:v for k,v in w.items() if v}
        if w:
            norm = inner(w,w)
            basis.append((w,norm))
            ans -= F(w.get(root,0)**2,norm)
    return ans


def spectra():
    # Binary tree of completed reads, with one shared physical data register.
    # Engine A never changes basis. B conditions on the rotated classical
    # data and propagates scalar amplitude ratios down a single path.
    report = []
    for angles, killed, unequal in (
            ([F(1,2), F(3,4)],set(),False),
            ([F(1,2), F(3,4)],{(0,), (1,0)},False),
            ([F(2,3), F(1,3), F(3,5)],{(0,1),(1,1,0)},False),
            ([F(1), F(1), F(1)],{(0,0),(1,0,1)},True),
            ([F(1,3), F(1,2)],{(0,), (1,)},False)):
        m = len(angles)
        data = list(product((0,1),repeat=m))
        check_rows = []
        def ratio(prefix):
            return F(1,3+sum(prefix)+len(prefix)) if unequal else F(1,2)
        def tree(prefix):
            i = len(prefix)
            if prefix in killed:
                for x in data:
                    check_rows.append({(prefix,x): F(1)})
            elif i < m:
                for b in (0,1):
                    child = prefix+(b,)
                    u = (-angles[i],F(1)) if b else (F(1),angles[i])
                    for env in product((0,1), repeat=m-1):
                        row = {}
                        for c in (0,1):
                            x = env[:i]+(c,)+env[i:]
                            row[prefix,x] = -ratio(child)*u[c]
                            row[child,x] = u[c]
                        check_rows.append(row)
                    tree(child)
        tree(())
        direct = squared_projection(check_rows, ((),(0,)*m))
        mixture = F(0)
        for x in data:
            probability = prod((a*a if b else 1)/(1+a*a)
                               for a,b in zip(angles,x))
            amplitude, norm = F(1), F(1)
            for i in range(1,m+1):
                if x[:i] in killed:
                    break
                amplitude *= ratio(x[:i])
                norm += amplitude**2
            else:
                mixture += probability/norm
        check(direct == mixture, direct, mixture)
        report.append({'rows':len(check_rows),'physical_projection':str(direct),
                       'conditional_paths':str(mixture),'vary_ratios':unequal})
    return report


def ising():
    # Order states as minus, plus. Engine A enumerates weighted paths in
    # short Gibbs intervals, using endpoint factors. B uses a stochastic
    # matrix and geometric waiting sums with the same finite deadline.
    reports = []
    for mat, vec in ((((3,2),(2,6)),(1,2)), (((5,2),(2,2)),(2,1)),
                     (((2,3),(3,2)),(1,1))):
        row = [sum(mat[a][b]*vec[b] for b in (0,1)) for a in (0,1)]
        z = sum(v*v for v in vec)
        rho = F(row[0],vec[0])
        check(rho == F(row[1],vec[1]))
        P = [[F(mat[a][b]*vec[b],row[a]) for b in (0,1)] for a in (0,1)]
        pi = [F(v*v,z) for v in vec]
        check(P[1][1]/P[0][0] == F(mat[1][1],mat[0][0]))
        check(P[0][0]*P[1][1]/(P[0][1]*P[1][0]) ==
              F(mat[0][0]*mat[1][1],mat[0][1]*mat[1][0]))
        count = 0
        for a,b in product((0,1), repeat=2):
            for limit in (2,4,9):
                mass, total = 0, 0
                for path in product((0,1),repeat=limit):
                    w = vec[path[0]]*vec[path[-1]]*prod(
                        mat[u][v] for u,v in zip(path,path[1:]))
                    total += w
                    if a in path[:-1] and path[path.index(a)+1] == b:
                        mass += w
                other = 1-a
                wait_mass = 1-pi[other]*P[other][other]**(limit-2)
                check(F(mass,total) == wait_mass*P[a][b])
                count += 1
        reports.append({'matrix':mat, 'deadline_comparisons':count,
                        'plus_given_minus':str(P[0][1]), 'plus_given_plus':str(P[1][1])})
    return reports


def masks():
    # One AND gate with a,b,c.  Engine A literally visits the active cube.
    # B derives all face and directed-pair counts using the law of the shares
    # and independent pads, without the coordinate generator for R.
    # Outputs: register, product, accumulator state, accumulator wire,
    # final comparison and exposure. Joint counts across different vertices
    # are deliberately NOT claimed to be independent.
    r = 3
    m = 2*r+4
    cube = list(product((0,1),repeat=m))
    def payload(x,pad,logical):
        a,b,c = logical
        u,v,w = x
        A,B,C = u^a,v^b,w^c
        terms = (u*v, u*B, A*v, A*B, w, C)
        out = [A, (A,B), (u,A)]
        acc = pad
        for t in terms:
            out.extend(((acc,t),acc^t))
            acc ^= t
        out.append((acc,pad))
        return out
    def concrete(z,logical):
        x = tuple(z[2*i]^z[2*i+1] for i in range(r))
        d,e,f,g = z[2*r:]
        pad = f^g^((sum(x)%2)*(d^e))^(d*e)
        return payload(x,pad,logical)
    def add(counter,h,k,w):
        for i,(a,b) in enumerate(zip(h,k)):
            counter[i,a,b] += w
    reference, tested = {}, 0
    for a,b in product((0,1), repeat=2):
        logical = (a,b,a*b)
        full = {z:concrete(z,logical) for z in cube}
        for j in range(m):
            literal, law = Counter(), Counter()
            for z in cube:
                if z[j] == 0:
                    y = z[:j]+(1,)+z[j+1:]
                    add(literal,full[z],full[y],1)
            for x in product((0,1), repeat=r):
                y = tuple(v^int(j//2==i) for i,v in enumerate(x))
                for p in (0,1):
                    pads = [1-p] if j >= 2*r+2 else [0,1]
                    mult = (1 << (m-1))//(2**r * 2 * len(pads))
                    for last in pads:
                        add(law,payload(x,p,logical),payload(y,last,logical),mult)
            check(literal == law,'pair law', logical,j)
            # Projecting either end also tests each of the two spacer faces.
            hidden = Counter({k:v for k,v in law.items() if k[0]!=2})
            check(reference.setdefault(j,hidden) == hidden,'leak',j,logical)
            tested += (1 << (m-1))
    return {'oriented_edges':tested, 'logical_inputs':4, 'dimensions':m,
            'vertex_histograms_per_edge_type':len(next(iter(full.values())))}


if __name__ == '__main__':
    results = {'scope':'finite checks only', 'kinetics':kinetics(),
               'clock_guards':sweep_paths(),'projection':spectra(),
               'mask_pairs':masks(),'ising':ising(),'status':'PASS'}
    Path(__file__).with_suffix('.run.json').write_text(
        json.dumps(results,indent=2,sort_keys=True)+'\n',encoding='utf-8')
