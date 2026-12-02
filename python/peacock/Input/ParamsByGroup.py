# This file is part of the MOOSE framework
# https://mooseframework.inl.gov
#
# All rights reserved, see COPYRIGHT for full restrictions
# https://github.com/idaholab/moose/blob/master/COPYRIGHT
#
# Licensed under LGPL 2.1, please see LICENSE for details
# https://www.gnu.org/licenses/lgpl-2.1.html

from PyQt5.QtWidgets import QTabWidget
from PyQt5.QtCore import pyqtSignal
from peacock.base.MooseWidget import MooseWidget
from .ParamsTable import ParamsTable


def tabSort(val):
    """
    Ugly way to make sure Main group is first followed
    by the rest in alphabetical order
    """
    if val == "Main":
        return "0000_Main"
    else:
        return "1111_%s" % val


class ParamsByGroup(QTabWidget, MooseWidget):
    """
    Creates tabs for each group in the parameters
    The default group is "Main"
    Signals:
        needBlockList[list]: List of paths that we need children of
        blockRenamed[BlockInfo, newname]: The block has been renamed
        changed: A value has changed
    """

    needBlockList = pyqtSignal(list)
    blockRenamed = pyqtSignal(object, str)
    changed = pyqtSignal()

    def __init__(self, block, params, type_block_map, **kwds):
        """
        Constructor.
        Input:
            block[BlockInfo]: The block that the parameters belong to.
            params[list[ParameterInfo]]: A list of parameters to show
        """
        super(ParamsByGroup, self).__init__(**kwds)
        self.params = params
        self.block = block
        self.type_block_map = type_block_map

        group_param_map = {"Main": []} if params or block.user_added else {}
        self.group_table_map = {}

        for p in self.params:
            group = p.group_name
            params = group_param_map.get(group, [])
            params.append(p)
            group_param_map[group] = params

        for g in sorted(group_param_map.keys(), key=tabSort):
            self._addGroup(g, group_param_map[g])

        if self.block.user_added:
            self.addName(self.block.name)
        self.setup()

    def _addGroup(self, name, parameters):
        table = ParamsTable(self.block, parameters, self.type_block_map)
        table.needBlockList.connect(self.needBlockList)
        table.blockRenamed.connect(self.blockRenamed)
        table.changed.connect(self.changed)
        self.addTab(table, name)
        self.group_table_map[name] = table
        table.updateWatchers()
        return table

    def _mainTable(self):
        # An empty block has no tabs until a name, type, or user parameter needs editing.
        if "Main" not in self.group_table_map:
            return self._addGroup("Main", [])
        return self.group_table_map["Main"]

    def addName(self, name):
        self._mainTable().addName(name)

    def updateType(self, type_name):
        self._mainTable().updateType(type_name)

    def addUserParam(self, param):
        return self._mainTable().addUserParam(param)

    def setWatchedBlockList(self, path, children):
        for i in range(self.count()):
            t = self.widget(i)
            t.setWatchedBlockList(path, children)

    def updateWatchers(self):
        for i in range(self.count()):
            t = self.widget(i)
            t.updateWatchers()

    def save(self):
        for i in range(self.count()):
            t = self.widget(i)
            t.save()
        self.changed.emit()

    def reset(self):
        for i in range(self.count()):
            t = self.widget(i)
            t.reset()

    def findTable(self, group):
        return self.group_table_map.get(group, None)

    def paramValue(self, name):
        for i in range(self.count()):
            t = self.widget(i)
            if t.paramValue(name):
                return t.paramValue(name)

    def getParamData(self):
        """
        Get the current parameter information.
        This is what is shown in the widget and is
        not necessarily the same values that would
        be in the ParameterInfo since the values
        might not have been saved yet.
        """
        param_data = {}
        for group, t in self.group_table_map.items():
            param_data.update(t.getCurrentParamData())
        return param_data

    def syncParamsFrom(self, prev):
        """
        Sync changes from another ParamsByGroup object to this one.
        Intended for use by ParamsByType. When the type changes
        we want to copy edited parameter values and comments from
        the previous type to this one.
        Input:
            prev[ParamsByGroup]: parameters to sync from
        """
        ignore = ["Name", "type"]
        for name, prev_p in prev.getParamData().items():
            if name in ignore:
                continue
            if prev_p["changed"] and not prev_p["user_added"]:
                t = self.findTable(prev_p["group"])
                if t:
                    t.setParamValue(name, prev_p["value"], prev_p["comments"])
