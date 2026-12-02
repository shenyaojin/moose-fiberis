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
from .. import base


def create(base_type):
    """
    Function for creating GeometricSource objects.
    """

    class GeometricSource(base_type):
        """
        Base class for geometric objects (e.g., cube, sphere, plane, etc.)
        """

        @staticmethod
        def getOptions():
            """
            Return the default options for this object.
            """
            opt = base_type.getOptions()
            opt.add("position", None, "The position of the object.", vtype=list)
            opt.add("scale", None, "The scale of the object.", vtype=float)
            return opt

        def __init__(self, vtkgeometric_type=None, **kwargs):
            super(GeometricSource, self).__init__(**kwargs)

            if not vtkgeometric_type:
                raise mooseutils.MooseException(
                    "The vtk source object type must be supplied."
                )

            self._vtksource = vtkgeometric_type()

            self._colormap = base.ColorMap()
            self._edge_actor = None

        def setVTKRenderer(self, renderer):
            if self._edge_actor is not None and self._vtkrenderer is not None:
                self._vtkrenderer.RemoveActor(self._edge_actor)
            super(GeometricSource, self).setVTKRenderer(renderer)
            if self._edge_actor is not None and renderer is not None:
                renderer.AddActor(self._edge_actor)

        def _updateEdges(self):
            # Modern OpenGL surface-edge shaders blend edges with the surface color.
            # Draw the actual cell edges as lines with the requested uniform edge color.
            if not isinstance(self._vtkactor, vtk.vtkActor) or vtk.VTK_MAJOR_VERSION < 9:
                return
            visible = self.isOptionValid("edges") and self.getOption("edges")
            if visible and self._edge_actor is None:
                self._edge_filter = vtk.vtkExtractEdges()
                mapper = vtk.vtkPolyDataMapper()
                mapper.SetInputConnection(self._edge_filter.GetOutputPort())
                mapper.ScalarVisibilityOff()
                self._edge_actor = vtk.vtkActor()
                self._edge_actor.SetMapper(mapper)
                self._edge_actor.PickableOff()
                self._edge_actor.UseBoundsOff()
                self._edge_actor.GetProperty().LightingOff()
                if self._vtkrenderer is not None:
                    self._vtkrenderer.AddActor(self._edge_actor)
            if self._edge_actor is not None:
                self._edge_actor.SetVisibility(visible and self._vtkactor.GetVisibility())
            if visible:
                prop = self._vtkactor.GetProperty()
                prop.EdgeVisibilityOff()
                self._edge_filter.SetInputConnection(self._vtkmapper.GetInputConnection(0, 0))
                self._edge_actor.SetUserMatrix(self._vtkactor.GetMatrix())
                edge = self._edge_actor.GetProperty()
                edge.SetColor(prop.GetEdgeColor())
                edge.SetOpacity(prop.GetOpacity())
                edge.SetLineWidth(prop.GetLineWidth())

        def usesNativeLines(self):
            return isinstance(self._vtkactor, vtk.vtkActor) and (
                isinstance(self._vtksource, vtk.vtkLineSource) or
                (self.isOptionValid("edges") and self.getOption("edges"))
            )

        def getVTKSource(self):
            """
            Return the vtk geometric object.
            """
            return self._vtksource

        def update(self, **kwargs):
            """
            Update the source object.
            """
            super(GeometricSource, self).update(**kwargs)

            if self.isOptionValid("position"):
                self._vtkactor.SetPosition(self.getOption("position"))

            if self.isOptionValid("scale"):
                self._vtkactor.SetScale(self.getOption("scale"))

            self._updateEdges()

    return GeometricSource
