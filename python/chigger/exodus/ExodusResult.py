# pylint: disable=missing-docstring
# This file is part of the MOOSE framework
# https://mooseframework.inl.gov
#
# All rights reserved, see COPYRIGHT for full restrictions
# https://github.com/idaholab/moose/blob/master/COPYRIGHT
#
# Licensed under LGPL 2.1, please see LICENSE for details
# https://www.gnu.org/licenses/lgpl-2.1.html

import vtk
import mooseutils
from .ExodusSource import ExodusSource
from .ExodusReader import ExodusReader
from .MultiAppExodusReader import MultiAppExodusReader
from .. import base
from .. import utils


class ExodusResult(base.ChiggerResult):
    """
    Result object to displaying ExodusII data from a single reader.
    """

    @staticmethod
    def getOptions():
        opt = base.ChiggerResult.getOptions()
        opt += ExodusSource.getOptions()
        opt.add(
            "explode",
            None,
            "When multiple sources are being used (e.g., NemesisReader) "
            "setting this to a value will cause the various sources to be "
            "'exploded' away from the center of the entire object.",
            vtype=float,
        )
        opt.add(
            "local_range",
            False,
            "Use local range when computing the default data range.",
        )

        return opt

    def __init__(self, reader, **kwargs):

        self.__owns_renderer = kwargs.get("renderer") is None
        self.__depth_sort = None
        self.__translucent_pass = None

        # Build the ExodusSource objects
        if isinstance(reader, ExodusReader):
            sources = [ExodusSource(reader)]
        elif isinstance(reader, MultiAppExodusReader):
            sources = [ExodusSource(r) for r in reader]
        else:
            raise mooseutils.MooseException(
                "The supplied object of type {} is not supported, "
                "only ExodusReader and MultiAppExodusReader objects "
                "may be utilized.".format(reader.__class__.__name__)
            )

        # Supply the sources to the base class
        super(ExodusResult, self).__init__(*sources, **kwargs)

    def update(self, **kwargs):
        super(ExodusResult, self).update(**kwargs)

        if vtk.vtkVersion.GetVTKMajorVersion() >= 9:
            self.__updateTranslucentSurface()

        # Do not mess with the range if there is a source without a variable
        if any([src.getCurrentVariableInformation() is None for src in self._sources]):
            return

        # Re-compute ranges for all sources
        rng = list(self.getRange(local=self.getOption("local_range")))
        if self.isOptionValid("range"):
            rng = self.getOption("range")
        else:
            if self.isOptionValid("min"):
                rng[0] = self.getOption("min")
            if self.isOptionValid("max"):
                rng[1] = self.getOption("max")

        if rng[0] > rng[1]:
            mooseutils.mooseDebug(
                "Minimum range greater than maximum:",
                rng[0],
                ">",
                rng[1],
                ", the range/min/max settings are being ignored.",
            )
            rng = list(self.getRange())

        for src in self._sources:
            src.getVTKMapper().SetScalarRange(rng)

        # Explode
        if self.isOptionValid("explode"):
            factor = self.getOption("explode")
            m = self.getCenter()
            for src in self._sources:
                c = src.getVTKActor().GetCenter()
                d = (c[0] - m[0], c[1] - m[1], c[2] - m[2])
                src.getVTKActor().AddPosition(
                    d[0] * factor, d[1] * factor, d[2] * factor
                )

    def usesDepthSorting(self):
        """Use ordered alpha blending for a single translucent Exodus surface."""
        opacity = self.getOption("opacity")
        return (
            self.__owns_renderer
            and len(self._sources) == 1
            and opacity is not None
            and 0.0 < opacity < 1.0
            and self._vtkrenderer.GetPass() in (None, self.__translucent_pass)
        )

    def __updateTranslucentSurface(self):
        if len(self._sources) != 1:
            return
        source = self._sources[0]
        mapper = source.getVTKMapper()
        port = mapper.GetInputConnection(0, 0)
        if self.__depth_sort and port == self.__depth_sort.GetOutputPort():
            port = self.__depth_sort.GetInputConnection(0, 0)

        if self.usesDepthSorting():
            # Asking for a camera before the renderer has a window prevents VTK
            # from framing the data in its viewport on the first render.
            if not self._vtkrenderer.IsActiveCameraCreated():
                if self._vtkrenderer.GetRenderWindow() is None:
                    return
                self._vtkrenderer.ResetCamera()
            if self.__depth_sort is None:
                self.__depth_sort = vtk.vtkDepthSortPolyData()
                self.__depth_sort.SetDirectionToBackToFront()
                self.__depth_sort.SetDepthSortModeToParametricCenter()
                self.__depth_sort.SortScalarsOff()
                self.__translucent_pass = vtk.vtkRenderStepsPass()
            self.__depth_sort.SetInputConnection(port)
            self.__depth_sort.SetCamera(self._vtkrenderer.GetActiveCamera())
            self.__depth_sort.SetProp3D(source.getVTKActor())
            mapper.SetInputConnection(self.__depth_sort.GetOutputPort())
            self._vtkrenderer.SetPass(self.__translucent_pass)
        elif self.__depth_sort is not None:
            mapper.SetInputConnection(port)
            if self._vtkrenderer.GetPass() == self.__translucent_pass:
                self._vtkrenderer.SetPass(None)
            self.__depth_sort = None
            self.__translucent_pass = None

    def getRange(self, **kwargs):
        """
        Return the min/max range for the selected variables and blocks/boundary/nodeset.

        NOTE: For the range to be restricted by block/boundary/nodest the reader must have
              "squeeze=True", which can be much slower.
        """
        self.checkUpdateState()
        rngs = []
        for src in self._sources:
            rng = src.getRange(**kwargs)
            if None not in rng:
                rngs.append(rng)
        return utils.get_min_max(*rngs)

    def getCenter(self):
        """
        Return the center (based on the bounds) of all the objects.
        """
        a, b = self.getBounds()
        return ((b[0] - a[0]) / 2.0, (b[1] - a[1]) / 2.0, (b[2] - a[2]) / 2.0)
