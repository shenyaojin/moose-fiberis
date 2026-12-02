# LinearFVAdvectionInflowRobinBC

This boundary condition imposes $\alpha\,\partial_n u+\beta u=\gamma$ at a normal
inflow for the steady transport equation $\boldsymbol v\cdot\nabla u=s$.
Supply the same constant velocity as the advection kernel and the total volume
source density $s$, including any source scaling. The boundary condition
evaluates the source and the three Robin coefficients at the face.

For the outward unit normal $\boldsymbol n$, the normal velocity
$v_n=\boldsymbol v\cdot\boldsymbol n$ must be negative and the tangential
velocity must vanish. The transport equation then gives the incoming derivative
and the Robin condition gives the incoming face value

!equation
\partial_n u = \frac{s}{v_n}, \qquad u_b = \frac{\gamma-\alpha s/v_n}{\beta}.

The value coefficient $\beta$ must be nonzero on every inflow face.
The face value supplies the advective flux directly. For a problem with
diffusion, use [LinearFVAdvectionDiffusionFunctorRobinBC.md].

At a subdomain interface, smooth data defined on both sides use the ordinary
face value. For a datum with a jump, list its parameter in
`interior_trace` to use the limit from the transported variable's block.
For example, `interior_trace = 'alpha source_density'` selects that side for
the gradient coefficient and the source while keeping the usual evaluation of
the other coefficients. A functor defined on just one side uses its available
trace by default.

## Example Input

!listing test/tests/linearfvbcs/robin/inflow-robin-flux.i block=LinearFVBCs/inflow

!syntax parameters /LinearFVBCs/LinearFVAdvectionInflowRobinBC

!syntax inputs /LinearFVBCs/LinearFVAdvectionInflowRobinBC

!syntax children /LinearFVBCs/LinearFVAdvectionInflowRobinBC
