-- ADR 0013 witness fixture A1 (no-write control): the same public effect with no condition.
-- It is public in both arms, never writes Lua state and never re-assigns its effect id.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_SINGLE)
	e:SetCode(EFFECT_PUBLIC)
	c:RegisterEffect(e)
	PW_EFFECT_A = e
	PW_EFFECT_A_INIT = e:GetFieldID()
end
