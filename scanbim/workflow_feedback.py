"""Shared V1-style progress feedback for every V2 model transport."""
from .review import model_signature
from .profile_parts import free_mesh_parts


def update_feedback(scene, tool, result, previous_revision):
    agent=scene.state['agent']
    previous=agent.get('workflow_feedback',{})
    changed=scene.state['model_revision']!=previous_revision
    compared=isinstance(result,dict) and (tool=='inspect_fit' and 'metrics' in result or
                 tool=='build_and_check_part' and 'fit' in result or
                 tool=='request_view' and bool(result.get('ifc_comparison')) or
                 tool in ('validate','review_model') and not result.get('error') and result.get('ok') is not False)
    feedback={
        'actions_since_geometry_change':0 if changed else previous.get('actions_since_geometry_change',0)+1,
        'actions_since_comparison':0 if compared else previous.get('actions_since_comparison',0)+1,
        'remaining_steps':None if agent.get('max_steps') is None and 'max_steps' in agent else max(0,agent.get('max_steps',60)-agent.get('step',0)),
        'guidance':'Choose the next useful investigation, tool experiment, construction or revision from current evidence. These counters describe progress; they do not prescribe an action or algorithm. Execution success alone is not geometric quality.',
        'completion_guidance':'Continue useful reconstruction while evidence and budget permit. Reconsider earlier hypotheses when the scan contradicts them; explain specific remaining obstacles if finishing partial.',
    }
    if feedback['actions_since_geometry_change']>=6:
        feedback['guidance']='Measured support should become a semantic IFC part when sufficient; choose a tractable part, build, compare and refine it. If evidence is missing, choose a targeted investigation or tool experiment. You choose methods and order; this is progress feedback, not a fixed gate.'
    free=free_mesh_parts(scene.state)
    if free:
        regular=sum(1 for e in scene.state['elements'] if e.get('parameters',{}).get('representation') in ('regular_profile_extrusion','regular_profile_sweep'))
        feedback['bim_conversion']={'free_mesh_parts':free[:20],'free_mesh_count':len(free),'regular_profile_parts':regular,
            'note':'Free meshes are an intermediate state. Measure the axis/gradient (derive_alignment), overlay the superstructure in many thin slices along this axis with section_stack (edge lines, consensus profile), determine the axis as alignment elements (fit_alignment_elements with edge lines parallel to the axis; freely smoothed axes have kinks), derive the regular cross-section, '
                   'split it into recognisable components (deck slab, cantilevers, edge caps, girders, surfacing, railings ...) and '
                   'build them with build_profile_part as detailed regular IFC solids; detect deck equipment (all railings, guardrails, fences) with '
                   'detect_deck_equipment and build each object with build_deck_equipment; otherwise '
                   'build detailed regular IFC solids with build_profile_part (with path for curves/gradients); then align the remaining components.'}
    experiment=result.get('experiment',result) if isinstance(result,dict) else {}
    if isinstance(experiment,dict) and 'ok' in experiment and experiment.get('id'):
        feedback['last_execution']={key:experiment.get(key) for key in ('id','ok','plugin','error','data_info') if key in experiment}
        feedback['last_execution']['note']='Execution has returned. Inspect its actual result/artifacts before dependent geometry or comparison; archive previews may omit fields.'
    reports=scene.state.get('fit_reports',[])
    if reports:
        report=reports[-1]
        element=next((e for e in scene.state['elements'] if e['id']==report['element_id']),None)
        feedback['latest_fit']={key:report.get(key) for key in ('id','element_id','metrics','comparison','selection_id','sampled','ifc_geometry')}
        feedback['latest_fit']['matches_current_geometry']=bool(element and model_signature(element)==report['element_signature'])
        feedback['fit_scope_note']='Mixed AABB points can include neighbours/terrain; use a supported local selection when needed. Low surface support can also reflect hidden surfaces, not only invented geometry. Choose and explain the appropriate evidence and tolerances.'
    if isinstance(result,dict) and result.get('error'):
        feedback['last_tool_error']={'tool':tool,'error':str(result['error'])[:500],
            'next_step':'Repair the input contract or query ifc_capabilities/tool_help. Do not turn an argument error into a claim that IFC or the scene lacks the feature.'}
    agent['workflow_feedback']=feedback
    return feedback
