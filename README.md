# Simply2D NMR provider

Six-nucleus chemical-shift prediction from an ordered collection of molecular
structures and reported conditions. Carbon results identify carbon atoms;
hydrogen results are attached-proton means; F/P/B/Si results identify native
symmetry groups. The implementation and qualification are in progress.

The authoritative scientific scope is in
[the implementation brief](notes/000_implementation_brief.txt). The
[layout and panel record](notes/001_repository_layout.txt) distinguish proposed
interfaces from implemented and qualified behavior.

`make help` is the operator entrypoint. Shared acquisition, complete locks,
offline builds, tests and deployment are supplied by the authenticated host hub.
Select `DOCKER_CONTEXT`, `WHEELHOUSE`, `NETWORK_INTERFACE`, `PROFILE` and
`DEPLOYMENT` explicitly for unattended operations. Credentials are provisioned
outside Git; ordinary startup does not copy or rotate them.

## Source and attribution

Native source: https://github.com/KratenaLab/simply2d at the committed
`model/upstream` Gitlink. Its MIT notice remains with the source.
Released models: https://researchdata.tuwien.ac.at/records/3grjr-bv496,
under the publisher's CC BY 4.0 data/model terms. Model preparation preserves
the original source identities and notices. These upstream terms do not select
a licence for newly authored integration code.
