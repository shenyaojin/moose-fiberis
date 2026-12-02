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
from .ExodusReader import ExodusReader
from .. import utils
from .. import base
from .. import filters


def _blendMeshEdgesInLinearLight(actor):
    """Composite flat OpenGL mesh edges over the lit sRGB surface in linear light."""
    shader = actor.GetShaderProperty()
    # The recent VTK mapper shades flat edges inside its triangle shader. Defer
    # that blend until the surface color is known. Tube edges and other render
    # passes have different shader code and retain their own lighting.
    shader.AddFragmentShaderReplacement(
        "  diffuseColor = mix(diffuseColor, vec3(0.0), emix * edgeOpacity);\n"
        "  ambientColor = mix( ambientColor, edgeColor, emix * edgeOpacity);",
        False,
        "#define CHIGGER_FLAT_EDGE_COVERAGE "
        "((chiggerSmoothEdges != 0 ? emix : step(0.5, emix)) * edgeOpacity)\n",
        False,
    )
    shader.AddFragmentShaderReplacement(
        "//VTK::Light::Impl",
        True,
        """//VTK::Light::Impl
#ifdef CHIGGER_FLAT_EDGE_COVERAGE
  vec3 face = clamp(fragOutput0.rgb, 0.0, 1.0);
  vec3 faceLinear = mix(pow((face + 0.055) / 1.055, vec3(2.4)), face / 12.92,
                        lessThanEqual(face, vec3(0.04045)));
  vec3 edgeLinear = mix(pow((edgeColor + 0.055) / 1.055, vec3(2.4)), edgeColor / 12.92,
                        lessThanEqual(edgeColor, vec3(0.04045)));
  vec3 color = mix(faceLinear, edgeLinear, CHIGGER_FLAT_EDGE_COVERAGE);
  fragOutput0.rgb = mix(1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055, 12.92 * color,
                        lessThanEqual(color, vec3(0.0031308)));
#endif
""",
        False,
    )


class ExodusSource(base.ChiggerSource):
    """
    Object for visualizing 3D volumes from an ExodusReader object.

    See ExodusReader for details regarding the ExodusII file support provided.

    Inputs:
        reader[ExodusReader]: The reader object containing the ExodusII file desired to be open.
        **kwargs: see ChiggerSource
    """

    FILTER_TYPES = [
        filters.ContourFilter,
        filters.ClipperFilterBase,
        filters.GeometryFilter,
        filters.TransformFilter,
        filters.TubeFilter,
        filters.RotationalExtrusionFilter,
    ]

    @staticmethod
    def getOptions():
        opt = base.ChiggerSource.getOptions()

        # Variable
        opt.add("variable", "The nodal or elemental variable to render.", vtype=str)
        opt.add(
            "component",
            -1,
            "The vector variable component to render (-1 plots the " " magnitude).",
            vtype=int,
            allow=[-1, 0, 1, 2],
        )

        # Subdomains/sidesets/nodesets
        opt.add(
            "nodeset",
            None,
            "A list of nodeset ids or names to display, use [] to display all "
            "nodesets.",
            vtype=list,
        )
        opt.add(
            "boundary",
            None,
            "A list of boundary ids (sideset) ids or names to display, use "
            "[] to display all sidesets",
            vtype=list,
        )
        opt.add(
            "block",
            [],
            "A list of subdomain (block) ids or names to display, use [] to "
            "dislpay all blocks.",
            vtype=list,
        )

        opt.add(
            "representation",
            "surface",
            "View volume representation.",
            allow=["surface", "wireframe", "points"],
        )
        opt.add("edge_smoothing", True, "Use fractional pixel coverage for flat surface edges.")

        opt.add(
            "range",
            "The range of data to display on the volume and colorbar; range takes "
            "precedence of min/max.",
            vtype=list,
        )
        opt.add("min", "The minimum range.", vtype=float)
        opt.add("max", "The maximum range.", vtype=float)

        # Colormap
        opt += base.ColorMap.getOptions()
        return opt

    def __init__(self, reader, **kwargs):
        super(ExodusSource, self).__init__(**kwargs)
        if vtk.vtkVersion.GetVTKMajorVersion() >= 9:
            _blendMeshEdgesInLinearLight(self.getVTKActor())

        if not isinstance(reader, ExodusReader):
            raise mooseutils.MooseException(
                "The supplied reader must be a "
                '"chigger.readers.ExodusReader", but a "{}" was '
                "provided.".format(type(reader).__name__)
            )

        self.__reader = reader
        self.__current_variable = None
        self._colormap = base.ColorMap()

        self.__extract_indices = []
        self.__vtkextractblock = vtk.vtkExtractBlock()
        self.__vtkextractblock.SetInputConnection(
            self.__reader.getVTKReader().GetOutputPort()
        )

        self._required_filters = [filters.GeometryFilter()]

    def usesMultisampling(self):
        """Use pixel coverage for mesh primitives and discontinuous planar fields."""
        if self.getOption("representation") in (
            "points",
            "wireframe",
        ) or self.isOptionValid("nodeset"):
            return True
        if self.getOption("filters"):
            return False
        if self.isOptionValid("min") or self.isOptionValid("max"):
            return True
        if self.__reader.getVTKReader().GetDimensionality() != 2:
            return False
        variable = self.__current_variable
        return (self.isOptionValid("range") and self.__reader.hasAdaptiveFiles()) or (
            variable is not None
            and variable.object_type == ExodusReader.ELEMENTAL
            and variable.num_components == 1
        )

    def getExodusReader(self):
        """
        Return the ExodusReader object.
        """
        return self.__reader

    def getCurrentVariableInformation(self):
        """
        Return the chigger ExodusReader object.
        """
        return self.__current_variable

    def getVTKSource(self):
        """
        Returns the vtkExtractBlock object used for pulling subdomain/sideset/nodeset data from the
        reader. (override)

        Returns:
            vtk.vtkExtractBlock (see ChiggerFilterSourceBase)
        """
        return self.__vtkextractblock

    def getBounds(self):
        """
        Return the extents of the active data objects.
        """
        self.checkUpdateState()

        return utils.get_bounds_min_max(*(data.GetBounds() for data in self.__selectedDataSets()))

    def __selectedDataSets(self):
        # vtkExtractBlock can prune single-child groups. Visit actual data sets at any depth.
        iterator = self.__vtkextractblock.GetOutput().NewIterator()
        iterator.VisitOnlyLeavesOn()
        iterator.SkipEmptyNodesOn()
        iterator.InitTraversal()
        while not iterator.IsDoneWithTraversal():
            data = vtk.vtkDataSet.SafeDownCast(iterator.GetCurrentDataObject())
            if data is not None:
                yield data
            iterator.GoToNextItem()

    def getRange(self, local=False):
        """
        Return range of the active variable and blocks.
        """
        self.checkUpdateState()
        if self.__current_variable is None:
            return (None, None)
        elif not local:
            return self.__getRange()
        else:
            return self.__getLocalRange()

    def __getRange(self):
        """
        Private version of range for the update method.
        """
        component = self.getOption("component")
        pairs = []
        for data in self.__selectedDataSets():
            array = self.__getActiveArray(data)
            if array is not None:
                pairs.append(array.GetRange(component))

        return utils.get_min_max(*pairs)

    def __getLocalRange(self):
        """
        Determine the range of visible items.
        """
        component = self.getOption("component")
        self.getVTKMapper().Update()  # required to have up-to-date ranges
        data = self.getVTKMapper().GetInput()
        out = self.__getActiveArray(data)
        if out is not None:
            return out.GetRange(component)
        else:
            return [None, None]

    def __getActiveArray(self, data):
        """
        Return the vtkArray for the current variable.

        Inputs:
            data[vtkUnstructuredGrid]: The VTK data object to extract array from.

        see __GetRange and __GetBounds
        """

        name = self.__current_variable.name
        if self.__current_variable.object_type == ExodusReader.ELEMENTAL:
            for a in range(data.GetCellData().GetNumberOfArrays()):
                if data.GetCellData().GetArrayName(a) == name:
                    return data.GetCellData().GetAbstractArray(a)

        elif self.__current_variable.object_type == ExodusReader.NODAL:
            for a in range(data.GetPointData().GetNumberOfArrays()):
                if data.GetPointData().GetArrayName(a) == name:
                    return data.GetPointData().GetAbstractArray(a)
        else:
            raise mooseutils.MooseException(
                "Unable to get the range for the "
                'variable "{}"'.format(self.__current_variable.name)
            )

    def needsUpdate(self):
        """
        Indicates if this object needs its update method called. (override)

        This adds checking of the contained reader, if the reader needs updating then so does this
        class.
        """
        needs_update = super(ExodusSource, self).needsUpdate()
        mooseutils.mooseDebug("ExodusSource.needsUpdate() = {}".format(needs_update))
        return needs_update or self.__reader.needsUpdate()

    def update(self, **kwargs):
        """
        Updates this object based on the reader and specified options.

        Inputs:
            see ChiggerSource
        """

        # Update the options, but do not call update from base class. See comment at end of this
        # method.
        self.setOptions(**kwargs)

        if vtk.vtkVersion.GetVTKMajorVersion() >= 9:
            uniforms = self.getVTKActor().GetShaderProperty().GetFragmentCustomUniforms()
            uniforms.SetUniformi("chiggerSmoothEdges", int(self.getOption("edge_smoothing")))

        # Update the reader, if needed
        if self.__reader.needsUpdate():
            self.__reader.update()

        # Enable all blocks (subdomains) if nothing is enabled
        block_info = self.__reader.getBlockInformation()
        for item in ["block", "boundary", "nodeset"]:
            if self.isOptionValid(item) and self.getOption(item) == []:
                self.setOption(
                    item,
                    [
                        item.name
                        for item in block_info[
                            getattr(ExodusReader, item.upper())
                        ].values()
                    ],
                )
        self.setNeedsUpdate(False)  # this function does not need to update again

        def get_indices(option, vtk_type):
            """
            Helper to populate vtkExtractBlock object from the selected blocks/sidesets/nodesets
            """
            indices = []
            if self.isOptionValid(option):
                blocks = self.getOption(option)
                for vtkid, item in block_info[vtk_type].items():
                    for name in blocks:
                        if (item.name == str(name)) or (str(name) == vtkid):
                            indices.append(item.multiblock_index)
            return indices

        extract_indices = get_indices("block", ExodusReader.BLOCK)
        extract_indices += get_indices("boundary", ExodusReader.SIDESET)
        extract_indices += get_indices("nodeset", ExodusReader.NODESET)

        if self.__extract_indices != extract_indices:
            self.__vtkextractblock.RemoveAllIndices()
            for index in extract_indices:
                self.__vtkextractblock.AddIndex(index)
            self.__extract_indices = extract_indices
        self.__vtkextractblock.Update()

        # Define the coloring to utilize for the object
        self.__updateVariable()

        # Representation
        if self.isOptionValid("representation"):
            func = "SetRepresentationTo{}".format(
                self.getOption("representation").title()
            )
            attr = getattr(self._vtkactor.GetProperty(), func)
            attr()

        # Without this the results can be less than ideal
        # (https://blog.kitware.com/what-is-interpolatescalarsbeforemapping-in-vtk/)
        self._vtkmapper.InterpolateScalarsBeforeMappingOn()

        # Call the base class method, this is done last because the reader and block extracting
        # needs to be in place before the filters can be applied
        super(ExodusSource, self).update()

    def __updateVariable(self):
        """
        Method to update the active variable to display on the object. (private)
        """

        def get_available_variables():
            """
            Returns a sting listing the available nodal and elemental variable names.
            """
            nvars = self.__reader.getVariableInformation(
                var_types=[ExodusReader.NODAL]
            ).keys()
            evars = self.__reader.getVariableInformation(
                var_types=[ExodusReader.ELEMENTAL]
            ).keys()
            msg = ["Nodal:"]
            msg += [" " + var for var in nvars]
            msg += ["\nElemental:"]
            msg += [" " + var for var in evars]
            return "".join(msg)

        # Define the active variable name
        available = self.__reader.getVariableInformation(
            var_types=[ExodusReader.NODAL, ExodusReader.ELEMENTAL]
        )

        # Case when no variable exists
        if not available:
            return

        default = available[list(available.keys())[0]]
        if not self.isOptionValid("variable"):
            varinfo = default
        else:
            var_name = self.getOption("variable")
            if var_name not in available:
                msg = (
                    "The variable '{}' provided does not exist, using '{}', available "
                    "variables include:\n{}"
                )
                mooseutils.mooseError(
                    msg.format(var_name, default.name, get_available_variables())
                )
                varinfo = default
            else:
                varinfo = available[var_name]

        # Update vtkMapper to the correct data mode
        if varinfo.object_type == ExodusReader.ELEMENTAL:
            self._vtkmapper.SetScalarModeToUseCellFieldData()
        elif varinfo.object_type == ExodusReader.NODAL:
            self._vtkmapper.SetScalarModeToUsePointFieldData()
        else:
            raise mooseutils.MooseException(
                "Unknown variable type, not sure how you made it here."
            )
        self.__current_variable = varinfo

        # Colormap
        if not self.isOptionValid("color"):
            self._colormap.setOptions(
                cmap=self.getOption("cmap"),
                cmap_reverse=self.getOption("cmap_reverse"),
                cmap_num_colors=self.getOption("cmap_num_colors"),
            )
            self._vtkmapper.SelectColorArray(varinfo.name)
            self._vtkmapper.SetLookupTable(self._colormap())
            self._vtkmapper.UseLookupTableScalarRangeOff()

        # Component
        component = -1  # Default component to utilize if not valid
        if self.isOptionValid("component"):
            component = self.getOption("component")

        if component == -1:
            self._vtkmapper.GetLookupTable().SetVectorModeToMagnitude()
        else:
            if component > varinfo.num_components:
                msg = 'Invalid component number ({}), the variable "{}" has {} components.'
                mooseutils.mooseError(
                    msg.format(component, varinfo.name, varinfo.num_components)
                )
            self._vtkmapper.GetLookupTable().SetVectorModeToComponent()
            self._vtkmapper.GetLookupTable().SetVectorComponent(component)

        # Range
        if (
            self.isOptionValid("min") or self.isOptionValid("max")
        ) and self.isOptionValid("range"):
            mooseutils.mooseError(
                'Both a "min" and/or "max" options has been set along with the '
                '"range" option, the "range" is being utilized, the others are '
                "ignored."
            )

        # Range
        rng = list(self.__getRange())  # Use range from all sources as the default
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
            rng = list(self.__getRange())

        self.getVTKMapper().SetScalarRange(rng)

        # Handle Elemental variables that are not everywhere on the domain
        varname = self.__current_variable.name
        block = self.getOption("block")
        if (self.__current_variable.object_type == ExodusReader.ELEMENTAL) and (
            block is not None
        ):
            blocks = list(self.__selectedDataSets())
            variable_arrays = [cell_data.GetArray(varname) for cell_data in (b.GetCellData() for b in blocks)]
            available = next((array for array in variable_arrays if array is not None), None)
            if available is None or all(array is not None for array in variable_arrays):
                return

            # vtkCompositeDataGeometryFilter retains only arrays common to its inputs.
            # Preserve the variable's shape and floating-point type across all blocks.
            floating = available.GetDataType() in (vtk.VTK_FLOAT, vtk.VTK_DOUBLE)
            for leaf, array in zip(blocks, variable_arrays):
                attrs = leaf.GetCellData()
                if array is None:
                    values = available.NewInstance() if floating else vtk.vtkDoubleArray()
                    values.SetName(varname)
                    values.SetNumberOfComponents(available.GetNumberOfComponents())
                    values.SetNumberOfTuples(leaf.GetNumberOfCells())
                    for component in range(values.GetNumberOfComponents()):
                        values.FillComponent(component, vtk.vtkMath.Nan())
                    attrs.AddArray(values)
                elif not floating:
                    # Integer arrays cannot store an undefined value on a different block.
                    values = vtk.vtkDoubleArray()
                    values.DeepCopy(array)
                    attrs.AddArray(values)
