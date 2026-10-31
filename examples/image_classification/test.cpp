#include <bits/stdc++.h>
using namespace std;

const int N = 200000;

int n, k;
vector<int> g[N + 1];
int distArr[N + 1];
int valArr[N + 1];
vector<pair<int,int>> up[N + 1];
vector<int> bestArr[N + 1];
char removedArr[N + 1];
int szArr[N + 1];
int parArr[N + 1];
vector<int> sources;

void build(int entry) {
    // collect component vertices
    vector<int> comp;
    comp.reserve(256);
    vector<int> st;
    st.push_back(entry);
    parArr[entry] = -1;
    while (!st.empty()) {
        int u = st.back(); st.pop_back();
        comp.push_back(u);
        for (int v : g[u]) if (!removedArr[v] && v != parArr[u]) {
            parArr[v] = u;
            st.push_back(v);
        }
    }
    int tot = (int)comp.size();
    for (int u : comp) szArr[u] = 1;
    for (int i = tot - 1; i >= 0; --i) {
        int u = comp[i];
        if (parArr[u] != -1) szArr[parArr[u]] += szArr[u];
    }
    int cent = entry;
    for (int u : comp) {
        int mx = tot - szArr[u];
        for (int v : g[u]) if (!removedArr[v] && v != parArr[u]) mx = max(mx, szArr[v]);
        if (mx <= tot / 2) { cent = u; break; }
    }
    // distances from cent
    struct Node {int u, p, d;};
    vector<Node> stack2;
    stack2.reserve(tot);
    stack2.push_back({cent, -1, 0});
    vector<pair<int,int>> col;
    col.reserve(tot);
    int maxd = 0;
    while (!stack2.empty()) {
        Node cur = stack2.back(); stack2.pop_back();
        int u = cur.u, p = cur.p, d = cur.d;
        col.emplace_back(u, d);
        if (d > maxd) maxd = d;
        for (int v : g[u]) if (v != p && !removedArr[v]) {
            stack2.push_back({v, u, d + 1});
        }
    }
    vector<int> tmp(maxd + 1, -1);
    for (auto &pr : col) {
        int u = pr.first;
        int du = pr.second;
        up[u].push_back({cent, du});
        int rem = valArr[u] - du;
        if (rem >= 0) {
            int lim = rem > maxd ? maxd : rem;
            if (tmp[lim] < valArr[u]) tmp[lim] = valArr[u];
        }
    }
    for (int i = maxd - 1; i >= 0; --i) if (tmp[i] < tmp[i + 1]) tmp[i] = tmp[i + 1];
    bestArr[cent] = move(tmp);
    removedArr[cent] = 1;
    for (int v : g[cent]) if (!removedArr[v]) build(v);
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    if (!(cin >> n)) return 0;
    for (int i = 0; i < n - 1; ++i) {
        int u, v; cin >> u >> v;
        g[u].push_back(v);
        g[v].push_back(u);
    }
    cin >> k;
    sources.resize(k);
    for (int i = 0; i < k; ++i) cin >> sources[i];
    for (int i = 1; i <= n; ++i) distArr[i] = -1;
    queue<int> q;
    for (int s : sources) {
        distArr[s] = 0;
        q.push(s);
    }
    while (!q.empty()) {
        int v = q.front(); q.pop();
        for (int to : g[v]) if (distArr[to] == -1) {
            distArr[to] = distArr[v] + 1;
            q.push(to);
        }
    }
    for (int i = 1; i <= n; ++i) valArr[i] = distArr[i];
    build(1);
    vector<int> ans(n + 1, 0);
    for (int v = 1; v <= n; ++v) {
        int mx = 0;
        for (auto &p : up[v]) {
            int cent = p.first;
            int d = p.second;
            const vector<int> &vec = bestArr[cent];
            if (d < (int)vec.size()) mx = max(mx, vec[d]);
        }
        ans[v] = mx;
    }
    vector<char> isSource(n + 1, 0);
    for (int s : sources) isSource[s] = 1;
    for (int v = 1; v <= n; ++v) if (isSource[v]) ans[v] = 0;
    for (int i = 1; i <= n; ++i) {
        if (i > 1) cout << ' ';
        cout << ans[i];
    }
    cout << '\n';
    return 0;
}